"""Text -> image retrieval evaluation on the Flickr8k-Turkish test split (1,000 images).

Setups
  (a) multilingual   : Turkish human captions -> clip-ViT-B-32-multilingual-v1 text encoder
  (b) mt_baseline    : Turkish human captions -> TR->EN MT (Helsinki-NLP/opus-mt-tr-en) -> CLIP ViT-B/32 text encoder
  (c) en_upper_bound : original English Flickr8k captions -> CLIP ViT-B/32 text encoder
  (a2) multilingual_mt_tr (extra): machine-translated Turkish captions from flickr8k-turkish-mt -> multilingual encoder
  (a_en) multilingual_en (sanity check): English captions -> multilingual encoder; also reports the cosine
         between multilingual(EN) and CLIP-text(EN) embeddings (the student should track its teacher)

The image side is always the OpenAI CLIP ViT-B/32 image encoder (sentence-transformers `clip-ViT-B-32`).
All embeddings are L2-normalized; similarity = dot product.

Galleries: `atasoglu/flickr8k-turkish` (2 human TR captions / image) and `atasoglu/flickr8k-turkish-mt`
(5 EN captions + MT TR / image) share the exact same 1,000 test images (byte-identical JPEGs).
They are joined by the MD5 of the JPEG bytes so that every setup ranks the same gallery.

Usage:
  python ml/eval_retrieval.py                 # all setups
  python ml/eval_retrieval.py --setups a b    # subset
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import Image as HFImage
from datasets import load_dataset
from PIL import Image
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "ml" / "cache"
OUT_DIR = ROOT / "ml" / "outputs"

TR_DATASET = "atasoglu/flickr8k-turkish"
MT_DATASET = "atasoglu/flickr8k-turkish-mt"
IMAGE_MODEL = "clip-ViT-B-32"
MULTI_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
TRANSLATOR_MODEL = "Helsinki-NLP/opus-mt-tr-en"
KS = (1, 5, 10)


# --------------------------------------------------------------------------- data

def load_test_data():
    """Return gallery images and the three caption sets, all indexed against the same gallery."""
    tr = load_dataset(TR_DATASET, split="test").cast_column("image", HFImage(decode=False))
    mt = load_dataset(MT_DATASET, split="test").cast_column("image", HFImage(decode=False))

    images, md5_to_idx = [], {}
    tr_caps, tr_gt = [], []
    for row in tr:
        b = row["image"]["bytes"]
        idx = len(images)
        md5_to_idx[hashlib.md5(b).hexdigest()] = idx
        images.append(Image.open(io.BytesIO(b)).convert("RGB"))
        for key in ("caption0", "caption1"):
            cap = (row[key] or "").strip()
            if cap:
                tr_caps.append(cap)
                tr_gt.append(idx)

    en_caps, en_gt, mttr_caps, mttr_gt = [], [], [], []
    unmatched = 0
    for row in mt:
        idx = md5_to_idx.get(hashlib.md5(row["image"]["bytes"]).hexdigest())
        if idx is None:
            unmatched += 1
            continue
        for cap in row["captions_en"]:
            en_caps.append(cap.strip())
            en_gt.append(idx)
        for cap in row["captions_tr"]:
            mttr_caps.append(cap.strip())
            mttr_gt.append(idx)
    if unmatched:
        raise RuntimeError(f"{unmatched} images of {MT_DATASET} test not found in {TR_DATASET} test")

    return {
        "images": images,
        "tr": (tr_caps, np.array(tr_gt)),
        "en": (en_caps, np.array(en_gt)),
        "mt_tr": (mttr_caps, np.array(mttr_gt)),
    }


# --------------------------------------------------------------------------- metrics

def retrieval_metrics(text_emb: np.ndarray, image_emb: np.ndarray, gt: np.ndarray) -> dict:
    """Recall@K and MRR for text->image retrieval. Embeddings must be L2-normalized."""
    t = torch.from_numpy(text_emb).float()
    i = torch.from_numpy(image_emb).float()
    sim = t @ i.T                                            # [Q, N]
    gt_t = torch.from_numpy(gt).long()
    gt_score = sim[torch.arange(len(gt_t)), gt_t].unsqueeze(1)
    rank = (sim > gt_score).sum(1)                           # 0-based rank of the correct image
    out = {f"R@{k}": (rank < k).float().mean().item() * 100 for k in KS}
    out["MRR"] = (1.0 / (rank.float() + 1)).mean().item() * 100
    out["median_rank"] = rank.float().median().item() + 1
    out["n_queries"] = int(len(gt))
    return out


# --------------------------------------------------------------------------- encoders

def l2n(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def encode_images(images, device) -> np.ndarray:
    cache = CACHE_DIR / "img_emb_clip_vitb32_test.npy"
    if cache.exists():
        print(f"[img] cached {cache.name}")
        return np.load(cache)
    model = SentenceTransformer(IMAGE_MODEL, device=device)
    t0 = time.perf_counter()
    emb = model.encode(images, batch_size=64, convert_to_numpy=True, show_progress_bar=True)
    print(f"[img] {len(images)} images in {time.perf_counter() - t0:.1f}s")
    emb = l2n(emb.astype(np.float32))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    return emb


def encode_texts(model_name: str, texts: list[str], device) -> np.ndarray:
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(texts, batch_size=128, convert_to_numpy=True, show_progress_bar=True)
    assert emb.shape[1] == 512, f"{model_name} output dim {emb.shape[1]} != 512"
    return l2n(emb.astype(np.float32))


def translate_tr_en(texts: list[str], device, cache_name: str = "tr_en_translations_test.json") -> list[str]:
    cache = CACHE_DIR / cache_name
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("model") == TRANSLATOR_MODEL and data.get("src") == texts:
            print(f"[mt] cached {cache.name}")
            return data["tgt"]
    from transformers import MarianMTModel, MarianTokenizer

    tok = MarianTokenizer.from_pretrained(TRANSLATOR_MODEL)
    model = MarianMTModel.from_pretrained(TRANSLATOR_MODEL).to(device).eval()
    out, bs = [], 64
    t0 = time.perf_counter()
    with torch.inference_mode():
        for s in range(0, len(texts), bs):
            batch = tok(texts[s:s + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            gen = model.generate(**batch, num_beams=4, max_new_tokens=128)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    print(f"[mt] translated {len(texts)} captions in {time.perf_counter() - t0:.1f}s")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model": TRANSLATOR_MODEL, "src": texts, "tgt": out}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    return out


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    all_setups = ["a", "b", "c", "a2", "a_en"]
    ap.add_argument("--setups", nargs="+", default=all_setups, choices=all_setups)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data = load_test_data()
    print(f"gallery={len(data['images'])}  tr_queries={len(data['tr'][0])}  "
          f"en_queries={len(data['en'][0])}  mt_tr_queries={len(data['mt_tr'][0])}")

    img_emb = encode_images(data["images"], args.device)
    results, samples = {}, {}

    if "a" in args.setups:
        caps, gt = data["tr"]
        results["a_multilingual"] = retrieval_metrics(encode_texts(MULTI_TEXT_MODEL, caps, args.device), img_emb, gt)
    if "b" in args.setups:
        caps, gt = data["tr"]
        en = translate_tr_en(caps, args.device)
        samples["b_translations"] = [{"tr": s, "en": t} for s, t in zip(caps[:8], en[:8])]
        results["b_mt_baseline"] = retrieval_metrics(encode_texts(IMAGE_MODEL, en, args.device), img_emb, gt)
    clip_en = None
    if "c" in args.setups or "a_en" in args.setups:
        caps, gt = data["en"]
        clip_en = encode_texts(IMAGE_MODEL, caps, args.device)
    if "c" in args.setups:
        results["c_en_upper_bound"] = retrieval_metrics(clip_en, img_emb, data["en"][1])
    if "a2" in args.setups:
        caps, gt = data["mt_tr"]
        results["a2_multilingual_mt_tr"] = retrieval_metrics(
            encode_texts(MULTI_TEXT_MODEL, caps, args.device), img_emb, gt)
    if "a_en" in args.setups:
        caps, gt = data["en"]
        multi_en = encode_texts(MULTI_TEXT_MODEL, caps, args.device)
        m = retrieval_metrics(multi_en, img_emb, gt)
        cos = (multi_en * clip_en).sum(1)
        m["cos_to_clip_text_mean"] = float(cos.mean())
        m["cos_to_clip_text_min"] = float(cos.min())
        results["a_en_multilingual_en"] = m
        print(f"[sanity] cos(multilingual(EN), CLIP-text(EN)): mean={cos.mean():.4f} min={cos.min():.4f}")

    print("\n| Setup | Queries | R@1 | R@5 | R@10 | MRR | Median rank |")
    print("|---|---|---|---|---|---|---|")
    for name, m in results.items():
        print(f"| {name} | {m['n_queries']} | {m['R@1']:.2f} | {m['R@5']:.2f} | {m['R@10']:.2f} "
              f"| {m['MRR']:.2f} | {m['median_rank']:.0f} |")

    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "image_model": IMAGE_MODEL, "multilingual_text_model": MULTI_TEXT_MODEL, "translator": TRANSLATOR_MODEL,
        "precision": "float32 (PyTorch, sentence-transformers)",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "eval_retrieval.json"
    out_file.write_text(json.dumps({"meta": meta, "results": results, "samples": samples}, ensure_ascii=False,
                                   indent=2), encoding="utf-8")
    print(f"\nsaved {out_file}")


if __name__ == "__main__":
    main()
