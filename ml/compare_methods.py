"""Compare text encoders on in-domain and out-of-domain Turkish text->image retrieval, with paired bootstrap tests.

Benchmarks
  flickr8k    : atasoglu/flickr8k-turkish test (1,000 images, 2 human TR captions each). In-domain for the
                fine-tuned models (trained on the train split of the same dataset; images disjoint).
  xm3600_test : test part of the fixed XM3600 split (ml/xm3600.py; 2,600 images). Out-of-domain; never used for
                training or model selection. The other 1,000 images (val part) may be used for model selection.

Methods (image side always the CLIP ViT-B/32 image encoder, L2-normalized, dot product)
  base     : clip-ViT-B-32-multilingual-v1 on Turkish captions
  mt       : Helsinki-NLP/opus-mt-tr-en (beam 4) -> CLIP ViT-B/32 text encoder
  <name>   : each fine-tuned checkpoint passed with --ft name=path, on Turkish captions
  en_upper : CLIP ViT-B/32 text encoder on the human English captions (different queries -> no paired test)
  <name>_on_en : the fine-tuned checkpoint on the same English captions

Significance: paired bootstrap over images (all captions of a resampled image move together). Reports the mean
difference, the 95% percentile CI and a two-sided bootstrap p-value (floor 1/B).

Near-duplicate guard: max CLIP image cosine between each XM3600 image and every Flickr8k-Turkish train/val image;
images at or above --dup-thr are excluded and reported.

Usage:
  python ml/compare_methods.py --ft ft1=models/finetuned/<run>/best --ft ft2=models/finetuned/<run2>/best
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

import eval_retrieval as ev
import xm3600


# --------------------------------------------------------------------------- metrics

def ranks(text_emb, img_emb, gt) -> np.ndarray:
    sim = torch.from_numpy(text_emb) @ torch.from_numpy(img_emb).T
    g = torch.from_numpy(gt).long()
    return (sim > sim[torch.arange(len(g)), g].unsqueeze(1)).sum(1).numpy()  # 0-based


def metrics_from_ranks(r: np.ndarray) -> dict:
    return {"R@1": float((r < 1).mean() * 100), "R@5": float((r < 5).mean() * 100),
            "R@10": float((r < 10).mean() * 100), "MRR": float((1 / (r + 1)).mean() * 100),
            "median_rank": float(np.median(r) + 1), "n_queries": int(len(r))}


def per_query_scores(r: np.ndarray) -> dict:
    return {"R@1": (r < 1).astype(np.float64), "R@5": (r < 5).astype(np.float64),
            "R@10": (r < 10).astype(np.float64), "MRR": 1.0 / (r + 1)}


def paired_bootstrap(r_a, r_b, gt, n_boot=10000, seed=0) -> dict:
    """Difference A - B (percentage points), resampling images with replacement."""
    rng = np.random.default_rng(seed)
    imgs, img_of_q = np.unique(gt, return_inverse=True)
    counts = np.bincount(img_of_q, minlength=len(imgs)).astype(np.float64)
    sa, sb = per_query_scores(r_a), per_query_scores(r_b)
    w = rng.multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=n_boot).astype(np.float64)  # [B, n_img]
    out = {}
    for k in sa:
        d_img = np.bincount(img_of_q, weights=sa[k] - sb[k], minlength=len(imgs))
        boot = (w @ d_img) / (w @ counts) * 100
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        out[k] = {"diff": float((sa[k] - sb[k]).mean() * 100),
                  "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                  "p_value": float(min(1.0, max(p, 1 / n_boot)))}
    return out


# --------------------------------------------------------------------------- evaluation

def enc_texts(model: SentenceTransformer, texts):
    e = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False)
    assert e.shape[1] == 512
    return ev.l2n(e.astype(np.float32))


def evaluate_all(name, img_emb, tr, en, mt_cache, models, ft_names, dev, n_boot):
    caps, gt = tr
    r = {"base": ranks(enc_texts(models["base"], caps), img_emb, gt),
         "mt": ranks(enc_texts(models["clip"], ev.translate_tr_en(caps, dev, cache_name=mt_cache)), img_emb, gt)}
    for f in ft_names:
        r[f] = ranks(enc_texts(models[f], caps), img_emb, gt)
    res = {"n_images": int(img_emb.shape[0]), "n_tr_queries": len(caps),
           "metrics": {k: metrics_from_ranks(v) for k, v in r.items()}}
    en_caps, en_gt = en
    res["metrics"]["en_upper"] = metrics_from_ranks(ranks(enc_texts(models["clip"], en_caps), img_emb, en_gt))
    for f in ft_names:
        res["metrics"][f"{f}_on_en"] = metrics_from_ranks(ranks(enc_texts(models[f], en_caps), img_emb, en_gt))
    comps = [("mt", "base")] + [(f, "mt") for f in ft_names] + [(f, "base") for f in ft_names]
    comps += [(b, a) for i, a in enumerate(ft_names) for b in ft_names[i + 1:]]
    res["bootstrap"] = {f"{a}_minus_{b}": paired_bootstrap(r[a], r[b], gt, n_boot) for a, b in comps}

    print(f"\n### {name}: {res['n_images']} images, {res['n_tr_queries']} TR queries, {len(en_caps)} EN queries")
    print("| Method | R@1 | R@5 | R@10 | MRR |\n|---|---|---|---|---|")
    for k, m in res["metrics"].items():
        print(f"| {k} | {m['R@1']:.2f} | {m['R@5']:.2f} | {m['R@10']:.2f} | {m['MRR']:.2f} |")
    for comp, b in res["bootstrap"].items():
        print(f"{comp}: " + "  ".join(f"{k} {v['diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] "
                                      f"p={v['p_value']:.4f}" for k, v in b.items()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", action="append", required=True, help="name=path of a fine-tuned checkpoint (repeatable)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--dup-thr", type=float, default=0.95)
    ap.add_argument("--out", default="compare_methods.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    ft = dict(x.split("=", 1) for x in args.ft)
    models = {"clip": SentenceTransformer(ev.IMAGE_MODEL, device=dev),
              "base": SentenceTransformer(ev.MULTI_TEXT_MODEL, device=dev)}
    models.update({k: SentenceTransformer(v, device=dev) for k, v in ft.items()})
    for m in models.values():
        m.eval()
    names = list(ft)
    results = {}

    # ---- in-domain: Flickr8k-Turkish test
    f8 = ev.load_test_data()
    f8_img = ev.encode_images(f8["images"], dev)
    results["flickr8k_test"] = evaluate_all("flickr8k-turkish test", f8_img, f8["tr"], f8["en"],
                                            "tr_en_translations_test.json", models, names, dev, args.n_boot)

    # ---- out-of-domain: XM3600 test part
    img_path = ev.CACHE_DIR / "img_emb_clip_vitb32_xm3600.npy"
    xm = xm3600.load_xm3600(with_images=not img_path.exists())
    if not img_path.exists():
        np.save(img_path, ev.l2n(models["clip"].encode(xm["images"], batch_size=64,
                                                       convert_to_numpy=True).astype(np.float32)))
    xm_img = np.load(img_path)
    train_emb = np.concatenate([np.load(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_train.npy"),
                                np.load(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_val.npy")])
    max_sim = (torch.from_numpy(xm_img) @ torch.from_numpy(train_emb).T).max(1).values.numpy()
    not_dup = max_sim < args.dup_thr
    keep = xm3600.split_masks(xm["ids"])["test"] & not_dup
    dup = {"threshold": args.dup_thr, "n_flagged_all": int((~not_dup).sum()),
           "max_sim_quantiles": {str(q): float(np.quantile(max_sim, q)) for q in (0.5, 0.9, 0.99, 1.0)}}
    print(f"\n[dup] xm3600 vs flickr8k-turkish train+val: {dup['n_flagged_all']} images with CLIP cos >= "
          f"{args.dup_thr} (quantiles {dup['max_sim_quantiles']})")
    results["xm3600_test"] = evaluate_all("xm3600 test part (tr)", xm_img[keep], xm3600.subset(xm["tr"], keep),
                                          xm3600.subset(xm["en"], keep), "tr_en_translations_xm3600_test.json",
                                          models, names, dev, args.n_boot)
    results["xm3600_test"]["near_duplicate_check"] = dup

    meta = {"date": datetime.now().isoformat(timespec="seconds"),
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "torch": torch.__version__, "ft_checkpoints": ft, "n_boot": args.n_boot,
            "translator": ev.TRANSLATOR_MODEL, "xm3600_source": xm3600.XM_DATASET,
            "xm3600_split": {"seed": xm3600.SPLIT_SEED, "n_val": xm3600.N_VAL}}
    ev.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ev.OUT_DIR / args.out
    out.write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
