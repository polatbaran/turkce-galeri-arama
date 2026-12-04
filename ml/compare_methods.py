"""Compare text encoders on in-domain and out-of-domain Turkish text->image retrieval, with paired bootstrap tests.

Benchmarks
  flickr8k : atasoglu/flickr8k-turkish test (1,000 images, 2 human TR captions each). In-domain for the
             fine-tuned model (trained on the train split of the same dataset; images disjoint, see finetune_tr.py).
  xm3600   : Crossmodal-3600 (floschne/xm3600 on the HF Hub), 3,600 Open Images photos from 36 regions,
             captions written by native speakers per language. `tr` split = queries, `en` split = upper bound.
             Out-of-domain: never used for training or model selection.

Methods (image side always CLIP ViT-B/32 image encoder, L2-normalized, dot product)
  base : clip-ViT-B-32-multilingual-v1 on Turkish captions
  mt   : Helsinki-NLP/opus-mt-tr-en (beam 4) -> CLIP ViT-B/32 text encoder
  ft   : fine-tuned multilingual encoder (--ft) on Turkish captions
  en   : CLIP ViT-B/32 text encoder on the human English captions (different queries -> no paired test)

Significance: paired bootstrap over images (all captions of a resampled image move together), B resamples.
Reports the mean difference, the 95% percentile CI and a two-sided bootstrap p-value.

Near-duplicate guard: max cosine similarity between each xm3600 image and every Flickr8k-Turkish train/val image
(CLIP image embeddings); images above --dup-thr are reported and excluded.

Usage:
  python ml/compare_methods.py --ft models/finetuned/<run>/best
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from sentence_transformers import SentenceTransformer

import eval_retrieval as ev

XM_DATASET = "floschne/xm3600"


# --------------------------------------------------------------------------- data

def load_xm3600():
    """Images plus TR and EN caption sets, joined by image_id (ordered as in the `tr` split)."""
    # load only the two language files we need (the full repo has 36 languages, ~6.6 GB)
    files = {lang: f"data/{lang}-00000-of-00001.parquet" for lang in ("tr", "en")}
    tr = load_dataset(XM_DATASET, data_files={"tr": files["tr"]}, split="tr")
    en = load_dataset(XM_DATASET, data_files={"en": files["en"]}, split="en").remove_columns(["image"])
    en_caps_by_id = {r["image_id"]: r["captions"] for r in en}

    images, ids = [], []
    tr_caps, tr_gt, en_caps, en_gt = [], [], [], []
    for r in tr:
        if r["image_id"] not in en_caps_by_id:
            continue
        idx = len(images)
        ids.append(r["image_id"])
        images.append(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
        for c in r["captions"]:
            if c and c.strip():
                tr_caps.append(c.strip())
                tr_gt.append(idx)
        for c in en_caps_by_id[r["image_id"]]:
            if c and c.strip():
                en_caps.append(c.strip())
                en_gt.append(idx)
    return {"images": images, "ids": ids,
            "tr": (tr_caps, np.array(tr_gt)), "en": (en_caps, np.array(en_gt))}


def subset(caps_gt, keep_mask):
    """Drop queries whose target image is excluded; re-index targets to the kept gallery."""
    caps, gt = caps_gt
    new_index = np.cumsum(keep_mask) - 1
    sel = keep_mask[gt]
    return [c for c, s in zip(caps, sel) if s], new_index[gt[sel]]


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
    imgs = np.unique(gt)
    # per-image sums and counts so that a bootstrap replicate is a weighted mean over images
    pos = {im: i for i, im in enumerate(imgs)}
    img_of_q = np.array([pos[g] for g in gt])
    counts = np.bincount(img_of_q, minlength=len(imgs)).astype(np.float64)
    sa, sb = per_query_scores(r_a), per_query_scores(r_b)
    out = {}
    w = rng.multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=n_boot).astype(np.float64)  # [B, n_img]
    for k in sa:
        d_img = np.bincount(img_of_q, weights=sa[k] - sb[k], minlength=len(imgs))
        boot = (w @ d_img) / (w @ counts) * 100
        obs = float((sa[k] - sb[k]).mean() * 100)
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        out[k] = {"diff": obs, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                  "p_value": float(min(1.0, max(p, 1 / n_boot)))}
    return out


# --------------------------------------------------------------------------- encoders

def enc_texts(model: SentenceTransformer, texts):
    e = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False)
    assert e.shape[1] == 512
    return ev.l2n(e.astype(np.float32))


def encode_gallery(clip: SentenceTransformer, images, cache_name: str) -> np.ndarray:
    path = ev.CACHE_DIR / cache_name
    if path.exists():
        return np.load(path)
    emb = ev.l2n(clip.encode(images, batch_size=64, convert_to_numpy=True).astype(np.float32))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


def evaluate_all(name, img_emb, tr, en, mt_cache, models, dev, n_boot):
    caps, gt = tr
    r = {
        "base": ranks(enc_texts(models["base"], caps), img_emb, gt),
        "mt": ranks(enc_texts(models["clip"], ev.translate_tr_en(caps, dev, cache_name=mt_cache)), img_emb, gt),
        "ft": ranks(enc_texts(models["ft"], caps), img_emb, gt),
    }
    res = {"n_images": int(img_emb.shape[0]), "n_tr_queries": len(caps),
           "metrics": {k: metrics_from_ranks(v) for k, v in r.items()}}
    en_caps, en_gt = en
    res["metrics"]["en_upper"] = metrics_from_ranks(ranks(enc_texts(models["clip"], en_caps), img_emb, en_gt))
    res["metrics"]["ft_on_en"] = metrics_from_ranks(ranks(enc_texts(models["ft"], en_caps), img_emb, en_gt))
    res["bootstrap"] = {"ft_minus_mt": paired_bootstrap(r["ft"], r["mt"], gt, n_boot),
                        "ft_minus_base": paired_bootstrap(r["ft"], r["base"], gt, n_boot),
                        "mt_minus_base": paired_bootstrap(r["mt"], r["base"], gt, n_boot)}
    print(f"\n### {name}: {res['n_images']} images, {res['n_tr_queries']} TR queries, {len(en_caps)} EN queries")
    print("| Method | R@1 | R@5 | R@10 | MRR |\n|---|---|---|---|---|")
    for k, m in res["metrics"].items():
        print(f"| {k} | {m['R@1']:.2f} | {m['R@5']:.2f} | {m['R@10']:.2f} | {m['MRR']:.2f} |")
    for comp, b in res["bootstrap"].items():
        print(f"{comp}: " + "  ".join(f"{k} {v['diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] p={v['p_value']:.4f}"
                                      for k, v in b.items()))
    return res


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", required=True, help="path to the fine-tuned SentenceTransformer checkpoint")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--dup-thr", type=float, default=0.95, help="CLIP image cosine above which an xm3600 image "
                                                                 "counts as a near-duplicate of a training image")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    models = {"clip": SentenceTransformer(ev.IMAGE_MODEL, device=dev),
              "base": SentenceTransformer(ev.MULTI_TEXT_MODEL, device=dev),
              "ft": SentenceTransformer(args.ft, device=dev)}
    for m in models.values():
        m.eval()
    results = {}

    # ---- in-domain: Flickr8k-Turkish test
    f8 = ev.load_test_data()
    f8_img = ev.encode_images(f8["images"], dev)
    results["flickr8k_test"] = evaluate_all("flickr8k-turkish test", f8_img, f8["tr"], f8["en"],
                                            "tr_en_translations_test.json", models, dev, args.n_boot)

    # ---- out-of-domain: XM3600
    xm = load_xm3600()
    xm_img = encode_gallery(models["clip"], xm["images"], "img_emb_clip_vitb32_xm3600.npy")
    train_emb = np.concatenate([np.load(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_train.npy"),
                                np.load(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_val.npy")])
    max_sim = (torch.from_numpy(xm_img) @ torch.from_numpy(train_emb).T).max(1).values.numpy()
    keep = max_sim < args.dup_thr
    dup = {"threshold": args.dup_thr, "n_flagged": int((~keep).sum()),
           "max_sim_quantiles": {q: float(np.quantile(max_sim, q)) for q in (0.5, 0.9, 0.99, 1.0)},
           "flagged_ids": [i for i, k in zip(xm["ids"], keep) if not k]}
    print(f"\n[dup] xm3600 vs flickr8k-turkish train+val: {dup['n_flagged']} images with CLIP cos >= {args.dup_thr} "
          f"(quantiles {dup['max_sim_quantiles']})")
    xm_tr, xm_en = subset(xm["tr"], keep), subset(xm["en"], keep)
    results["xm3600"] = evaluate_all("xm3600 (tr)", xm_img[keep], xm_tr, xm_en,
                                     "tr_en_translations_xm3600.json", models, dev, args.n_boot)
    results["xm3600"]["near_duplicate_check"] = dup

    meta = {"date": datetime.now().isoformat(timespec="seconds"),
            "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "torch": torch.__version__, "ft_checkpoint": str(Path(args.ft)), "n_boot": args.n_boot,
            "translator": ev.TRANSLATOR_MODEL, "xm3600_source": XM_DATASET}
    ev.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ev.OUT_DIR / "compare_methods.json"
    out.write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
