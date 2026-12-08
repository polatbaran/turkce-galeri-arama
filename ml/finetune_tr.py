"""Fine-tune the multilingual CLIP text encoder for Turkish (architecture unchanged).

Student: sentence-transformers/clip-ViT-B-32-multilingual-v1
         (DistilBERT multilingual cased -> mean pooling 768 -> Dense 768->512, no bias). All weights trainable.

Losses (--loss):
  distill     : parallel-sentence distillation on atasoglu/flickr8k-turkish-mt (train):
                1 - cos(student(TR_mt), teacher(EN)) + 1 - cos(student(EN), teacher(EN))
                teacher = CLIP ViT-B/32 text encoder (frozen, embeddings precomputed).
  contrastive : symmetric InfoNCE between student(TR_human) and frozen CLIP ViT-B/32 image embeddings,
                atasoglu/flickr8k-turkish (train, human-written Turkish captions). One caption per image per batch,
                so every batch has distinct images (no false negatives from caption duplicates).
  both        : contrastive + lambda * distill (one batch of each per step).

Model selection: R@1 on the Turkish human-caption validation split (flickr8k-turkish validation, 1,000 images).
The test split is evaluated once, with the best checkpoint, at the end.

Leakage guard: asserts (by JPEG MD5) that no test image occurs in any train/validation split used here.

General-domain distillation (--corpus): extra (EN, TR) pairs from ml/build_tr_corpus.py (COCO / Conceptual
Captions, translated EN->TR offline) are added to the distillation pool. With --select-on xm the checkpoint is
selected on the XM3600 validation part (ml/xm3600.py); the XM3600 test part is never touched here.

Usage:
  python ml/finetune_tr.py --loss both
  python ml/finetune_tr.py --loss distill --max-steps 20      # smoke test
  python ml/finetune_tr.py --loss both --corpus ml/cache/corpus_coco_100000.jsonl ml/cache/corpus_cc_100000.jsonl \
      --distill-bs 128 --steps-per-epoch 500 --select-on xm
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image
from sentence_transformers import SentenceTransformer

import eval_retrieval as ev
import xm3600

ROOT = Path(__file__).resolve().parent.parent
FT_DIR = ROOT / "models" / "finetuned"


# --------------------------------------------------------------------------- data

def _md5_rows(ds):
    return [hashlib.md5(r["image"]["bytes"]).hexdigest() for r in ds]


def load_split(name, split):
    return load_dataset(name, split=split).cast_column("image", HFImage(decode=False))


def leakage_check(test_md5: set[str]) -> dict:
    report = {}
    for name in (ev.TR_DATASET, ev.MT_DATASET):
        for split in ("train", "validation"):
            hits = len(test_md5 & set(_md5_rows(load_split(name, split))))
            report[f"{name}:{split}"] = hits
            assert hits == 0, f"LEAKAGE: {hits} test images found in {name}:{split}"
    return report


def tr_human_split(split):
    """Images (PIL) and per-image list of human Turkish captions from flickr8k-turkish."""
    ds = load_split(ev.TR_DATASET, split)
    images, caps = [], []
    for r in ds:
        c = [x.strip() for x in (r["caption0"], r["caption1"]) if x and x.strip()]
        if not c:
            continue
        images.append(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
        caps.append(c)
    return images, caps


def mt_pairs_train():
    """Parallel (TR_mt, EN) caption pairs from flickr8k-turkish-mt train."""
    ds = load_dataset(ev.MT_DATASET, split="train").remove_columns(["image"])
    pairs = []
    for r in ds:
        for tr, en in zip(r["captions_tr"], r["captions_en"]):
            if tr.strip() and en.strip():
                pairs.append((tr.strip(), en.strip()))
    return pairs


def cached(path: Path, fn):
    if path.exists():
        return np.load(path)
    arr = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


# --------------------------------------------------------------------------- model helpers

def student_forward(model: SentenceTransformer, texts: list[str], device) -> torch.Tensor:
    prep = getattr(model, "preprocess", None) or model.tokenize   # sentence-transformers >= 6 renamed tokenize
    feats = prep(texts)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return model(feats)["sentence_embedding"]


@torch.no_grad()
def encode_eval(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    model.eval()
    emb = model.encode(texts, batch_size=256, convert_to_numpy=True, show_progress_bar=False)
    return ev.l2n(emb.astype(np.float32))


def evaluate(model, caps_per_image, img_emb) -> dict:
    texts, gt = [], []
    for i, cs in enumerate(caps_per_image):
        texts.extend(cs)
        gt.extend([i] * len(cs))
    return ev.retrieval_metrics(encode_eval(model, texts), img_emb, np.array(gt))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", choices=["distill", "contrastive", "both"], required=True)
    ap.add_argument("--epochs", type=int, default=10, help="1 epoch = one pass over the 6,000 train images")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test); 0 = off")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temp", type=float, default=0.05, help="InfoNCE temperature (fixed)")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the distillation loss in 'both'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--corpus", nargs="*", default=[],
                    help="extra (en, tr) jsonl files from build_tr_corpus.py, added to the distillation pool")
    ap.add_argument("--distill-bs", type=int, default=0, help="pairs per distillation batch (0 = --bs)")
    ap.add_argument("--steps-per-epoch", type=int, default=0,
                    help="0 = one pass over the 6,000 Flickr8k train images (93 steps at bs 64)")
    ap.add_argument("--select-on", choices=["flickr", "xm"], default="flickr",
                    help="validation set for model selection: Flickr8k-Turkish val or the XM3600 val part")
    ap.add_argument("--mem-fraction", type=float, default=0.85, help="cap on the CUDA allocator (see main)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.distill_bs = args.distill_bs or args.bs

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = args.device
    if dev == "cuda":
        # On Windows (WDDM) exceeding VRAM silently spills to system RAM and slows training ~6x;
        # cap the allocator so that we get an explicit OOM instead.
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    run_name = f"{args.loss}_ep{args.epochs}_lr{args.lr:g}_bs{args.bs}" + (f"_lam{args.lam:g}" if args.loss == "both" else "")
    if args.corpus:
        run_name += "_corpus-" + "+".join(Path(c).stem.replace("corpus_", "") for c in args.corpus)
    if args.distill_bs != args.bs:
        run_name += f"_dbs{args.distill_bs}"
    if args.steps_per_epoch:
        run_name += f"_spe{args.steps_per_epoch}"
    if args.select_on != "flickr":
        run_name += f"_sel-{args.select_on}"
    if args.max_steps:
        run_name += f"_smoke{args.max_steps}"
    out_dir = FT_DIR / run_name

    # ---- data + leakage guard
    test = ev.load_test_data()
    test_md5 = {hashlib.md5(r["image"]["bytes"]).hexdigest() for r in load_split(ev.TR_DATASET, "test")}
    leak = leakage_check(test_md5)
    print("[leak] test images in train/val splits:", leak)

    train_imgs, train_caps = tr_human_split("train")
    val_imgs, val_caps = tr_human_split("validation")
    pairs = mt_pairs_train()
    n_flickr_pairs = len(pairs)
    corpus_sizes = {}
    for c in args.corpus:
        rows = [json.loads(line) for line in Path(c).open(encoding="utf-8-sig") if line.strip()]
        corpus_sizes[Path(c).name] = len(rows)
        pairs.extend((r["tr"].strip(), r["en"].strip()) for r in rows)
    print(f"[data] train images={len(train_imgs)} (human TR caps={sum(map(len, train_caps))}), "
          f"val images={len(val_imgs)}, flickr mt pairs={n_flickr_pairs}, corpus pairs={corpus_sizes}")

    # ---- frozen embeddings (CLIP image encoder, CLIP text encoder as teacher)
    clip = SentenceTransformer(ev.IMAGE_MODEL, device=dev)
    enc_img = lambda ims: ev.l2n(clip.encode(ims, batch_size=64, convert_to_numpy=True).astype(np.float32))
    train_img_emb = cached(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_train.npy", lambda: enc_img(train_imgs))
    val_img_emb = cached(ev.CACHE_DIR / "img_emb_clip_vitb32_tr_val.npy", lambda: enc_img(val_imgs))
    test_img_emb = ev.encode_images(test["images"], dev)
    enc_txt = lambda txt: clip.encode(txt, batch_size=256, convert_to_numpy=True).astype(np.float32)
    teacher_parts = [cached(ev.CACHE_DIR / "teacher_clip_text_mt_train_en.npy",
                            lambda: enc_txt([p[1] for p in pairs[:n_flickr_pairs]]))]
    start = n_flickr_pairs
    for c in args.corpus:
        n = corpus_sizes[Path(c).name]
        teacher_parts.append(cached(ev.CACHE_DIR / f"teacher_clip_text_{Path(c).stem}.npy",
                                    lambda s=start, n=n: enc_txt([p[1] for p in pairs[s:s + n]])))
        start += n
    teacher_en = np.concatenate(teacher_parts)
    assert len(teacher_en) == len(pairs)

    xm_val = None
    if args.select_on == "xm":
        xm = xm3600.load_xm3600(with_images=False)
        xm_img_path = ev.CACHE_DIR / "img_emb_clip_vitb32_xm3600.npy"
        if not xm_img_path.exists():
            np.save(xm_img_path, enc_img(xm3600.load_xm3600(with_images=True)["images"]))
        mask = xm3600.split_masks(xm["ids"])["val"]
        caps, gt = xm3600.subset(xm["tr"], mask)
        per_img = [[] for _ in range(int(mask.sum()))]
        for c, g in zip(caps, gt):
            per_img[g].append(c)
        xm_val = (per_img, np.load(xm_img_path)[mask])
        print(f"[data] xm3600 val part: {mask.sum()} images, {len(caps)} TR queries (selection set)")
    del clip, train_imgs, val_imgs
    torch.cuda.empty_cache()

    train_img_t = torch.from_numpy(train_img_emb).to(dev)
    teacher_t = torch.from_numpy(teacher_en).to(dev)

    # ---- student
    student = SentenceTransformer(ev.MULTI_TEXT_MODEL, device=dev)
    base_val = evaluate(student, val_caps, val_img_emb)
    print(f"[val] before fine-tuning: R@1={base_val['R@1']:.2f} MRR={base_val['MRR']:.2f}")
    if xm_val:
        base_xm = evaluate(student, *xm_val)
        base_val["xm_val"] = base_xm
        print(f"[val] xm3600 val before fine-tuning: R@1={base_xm['R@1']:.2f} MRR={base_xm['MRR']:.2f}")

    steps_per_epoch = args.steps_per_epoch or len(train_caps) // args.bs
    total_steps = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (total_steps - s) / max(1, total_steps - warmup))
        if s >= warmup else (s + 1) / warmup)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pair_order = np.random.permutation(len(pairs))
    pair_ptr = 0

    def next_pair_batch():
        nonlocal pair_ptr, pair_order
        if pair_ptr + args.distill_bs > len(pair_order):
            pair_order, pair_ptr = np.random.permutation(len(pairs)), 0
        idx = pair_order[pair_ptr:pair_ptr + args.distill_bs]
        pair_ptr += args.distill_bs
        return idx

    def image_batches():
        """Endless stream of distinct-image batches; reshuffles after each full pass (remainder dropped)."""
        while True:
            order = np.random.permutation(len(train_caps))
            for b in range(len(order) // args.bs):
                yield order[b * args.bs:(b + 1) * args.bs]

    img_stream = image_batches()
    sel_key = "xm_val_R@1" if args.select_on == "xm" else "val_R@1"
    history, best, step = [], None, 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        student.train()
        run_loss = []
        for b in range(steps_per_epoch):
            if args.max_steps and step >= args.max_steps:
                break
            # Each loss term is backpropagated separately (gradients accumulate): same gradient as
            # backpropagating the sum, but only one batch's activations are alive at a time. The heavier
            # distillation term (2 x distill_bs sentences) runs first, before any gradient buffers exist.
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            if args.loss in ("distill", "both"):
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    idx = next_pair_batch()
                    tr_txt = [pairs[i][0] for i in idx]
                    en_txt = [pairs[i][1] for i in idx]
                    s = student_forward(student, tr_txt + en_txt, dev).float()
                    tgt = teacher_t[idx].repeat(2, 1)
                    w = args.lam if args.loss == "both" else 1.0
                    ld = w * (1 - F.cosine_similarity(s, tgt, dim=-1)).mean()
                scaler.scale(ld).backward()
                loss_val += ld.item()
                del s, ld
            if args.loss in ("contrastive", "both"):
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    ids = next(img_stream)
                    texts = [random.choice(train_caps[i]) for i in ids]
                    t = F.normalize(student_forward(student, texts, dev).float(), dim=-1)
                    logits = t @ train_img_t[ids].T / args.temp
                    target = torch.arange(len(ids), device=dev)
                    lc = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
                scaler.scale(lc).backward()
                loss_val += lc.item()
                del t, logits, lc
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss.append(loss_val)
            step += 1
            if args.log_every and step % args.log_every == 0:
                el = time.perf_counter() - t0
                mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
                print(f"  step {step}/{total_steps} loss={np.mean(run_loss[-args.log_every:]):.4f} "
                      f"{step / el:.2f} step/s peak_mem={mem:.2f} GiB", flush=True)

        val = evaluate(student, val_caps, val_img_emb)
        rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(run_loss)) if run_loss else None,
               "val_R@1": val["R@1"], "val_R@5": val["R@5"], "val_R@10": val["R@10"], "val_MRR": val["MRR"]}
        msg = f"val R@1={val['R@1']:.2f} R@10={val['R@10']:.2f} MRR={val['MRR']:.2f}"
        if xm_val:
            xv = evaluate(student, *xm_val)
            rec.update({"xm_val_R@1": xv["R@1"], "xm_val_R@5": xv["R@5"], "xm_val_R@10": xv["R@10"],
                        "xm_val_MRR": xv["MRR"]})
            msg += f" | xm val R@1={xv['R@1']:.2f} R@10={xv['R@10']:.2f} MRR={xv['MRR']:.2f}"
        if dev == "cuda":
            torch.cuda.empty_cache()  # release evaluation blocks; limits fragmentation under the memory cap
        rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
        history.append(rec)
        print(f"[ep {epoch:2d}] step={step} loss={rec['train_loss']:.4f} {msg} ({rec['elapsed_s']}s)", flush=True)
        if best is None or rec[sel_key] > best[sel_key]:
            best = rec
            student.save(str(out_dir / "best"))
        if args.max_steps and step >= args.max_steps:
            break

    train_time = time.perf_counter() - t0

    # ---- final test evaluation with the best checkpoint (by validation R@1)
    best_model = SentenceTransformer(str(out_dir / "best"), device=dev)
    caps, gt = test["tr"]
    test_tr = ev.retrieval_metrics(encode_eval(best_model, caps), test_img_emb, gt)
    caps, gt = test["en"]
    multi_en = encode_eval(best_model, caps)
    test_en = ev.retrieval_metrics(multi_en, test_img_emb, gt)
    print(f"[test] best epoch {best['epoch']}: TR human R@1={test_tr['R@1']:.2f} R@5={test_tr['R@5']:.2f} "
          f"R@10={test_tr['R@10']:.2f} MRR={test_tr['MRR']:.2f} | EN R@1={test_en['R@1']:.2f}")

    result = {
        "meta": {"date": datetime.now().isoformat(timespec="seconds"),
                 "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                 "torch": torch.__version__, "args": vars(args), "run_name": run_name,
                 "train_time_s": round(train_time, 1), "steps": step, "steps_per_epoch": steps_per_epoch,
                 "leakage_check": leak, "n_flickr_mt_pairs": n_flickr_pairs, "corpus_pairs": corpus_sizes,
                 "select_on": sel_key},
        "val_before": base_val, "history": history, "best": best,
        "test_tr_human": test_tr, "test_en": test_en,
    }
    ev.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ev.OUT_DIR / f"finetune_{run_name}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out} and checkpoint {out_dir / 'best'}")


if __name__ == "__main__":
    main()
