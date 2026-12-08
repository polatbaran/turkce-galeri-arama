"""Parity of the ONNX encoders (float32 and int8) with the PyTorch SentenceTransformer models, and retrieval
accuracy of the ONNX pipelines.

1. Text parity: Turkish/English sentences of different lengths (one over 128 tokens -> truncation), each encoded
   alone (batch 1, no padding) and all together (one padded batch). Cosine to SentenceTransformer.encode.
2. Image parity: 64 Flickr8k test photos. Reference = SentenceTransformer (HF CLIPProcessor + PyTorch).
   ONNX side uses this file's own NumPy/PIL preprocessing (clip_preprocess), i.e. the steps the Android app has
   to reproduce; it is also compared with CLIPProcessor pixel by pixel.
3. Retrieval: Flickr8k-Turkish test and the XM3600 test part with PyTorch, ONNX fp32, ONNX int8 and
   int8-text + fp32-image; paired bootstrap of int8 vs PyTorch.

All ONNX inference here runs on the PC CPU (onnxruntime CPUExecutionProvider); timings are PC numbers, not phone.

Usage: python ml/verify_parity.py [--n-boot 10000]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

import compare_methods as cm
import eval_retrieval as ev
import xm3600

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CACHE = ev.CACHE_DIR
MAX_LEN = 128

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

SENTENCES = [
    "Köpek.",
    "Sahilde gün batımını izleyen iki kişi.",
    "Kırmızı bir top ile oynayan küçük kahverengi köpek çimenlerin üzerinde koşuyor.",
    "Karla kaplı dağların önünde, üzerinde küçük bir kayık bulunan sakin bir göl.",
    "Doğum günü pastasının üzerindeki mumları üfleyen gözlüklü bir çocuk ve onu alkışlayan ailesi.",
    "İstanbul'da Galata Kulesi'nin önünde fotoğraf çektiren turistler.",
    "Şişli'de ığdır çiçeği, öğle güneşi, üç çocuk ve ağaçlar.",
    "A man riding a bicycle on a city street.",
    " ".join(["Uzun bir cümle: parkta yürüyen insanlar, bisiklet süren çocuklar ve bankta oturan yaşlılar."] * 12),
]


# --------------------------------------------------------------------------- preprocessing (app reference)

def clip_preprocess(img: Image.Image) -> np.ndarray:
    """Short side -> 224 (bicubic), center crop 224x224, /255, CLIP mean/std, CHW float32."""
    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = 224, int(224 * h / w)
    else:
        nw, nh = int(224 * w / h), 224
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - 224) // 2, (nh - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - CLIP_MEAN) / CLIP_STD
    return x.transpose(2, 0, 1)


# --------------------------------------------------------------------------- ONNX helpers

def session(name: str) -> ort.InferenceSession:
    return ort.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])


def onnx_text(sess, tok, texts, bs=64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
        out.append(sess.run(None, {"input_ids": b["input_ids"].astype(np.int64),
                                   "attention_mask": b["attention_mask"].astype(np.int64)})[0])
    return np.concatenate(out)


def onnx_images(sess, images, bs=32) -> np.ndarray:
    out = []
    for i in range(0, len(images), bs):
        x = np.stack([clip_preprocess(im) for im in images[i:i + bs]])
        out.append(sess.run(None, {"pixel_values": x})[0])
    return np.concatenate(out)


def cos_rows(a, b) -> np.ndarray:
    return (ev.l2n(a) * ev.l2n(b)).sum(1)


def cached(name, fn):
    p = CACHE / name
    if p.exists():
        return np.load(p)
    t0 = time.perf_counter()
    x = fn()
    print(f"  [{name}] {time.perf_counter() - t0:.1f}s")
    np.save(p, x)
    return x


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    meta = json.loads((MODELS / "export_meta.json").read_text(encoding="utf-8"))
    text_model_path = str(ROOT / meta["text_model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"meta": meta, "ort": ort.__version__, "provider": "CPUExecutionProvider"}

    st_text = SentenceTransformer(text_model_path, device=dev)
    st_img = SentenceTransformer(ev.IMAGE_MODEL, device=dev)
    tok = st_text.tokenizer
    sess = {k: session(f"{k}.onnx") for k in
            ("text_encoder_fp32", "text_encoder_int8", "image_encoder_fp32", "image_encoder_int8")}
    for k, s in sess.items():
        res.setdefault("file_mib", {})[k] = round((MODELS / f"{k}.onnx").stat().st_size / 2**20, 1)

    # ---- 1. text parity
    n_tok = [len(tok(s, truncation=True, max_length=MAX_LEN)["input_ids"]) for s in SENTENCES]
    ref = st_text.encode(SENTENCES, convert_to_numpy=True)
    res["text_parity"] = {"n_tokens": n_tok}
    print(f"\n[text parity] {len(SENTENCES)} sentences, tokens {n_tok}")
    for k in ("text_encoder_fp32", "text_encoder_int8"):
        single = np.concatenate([onnx_text(sess[k], tok, [s]) for s in SENTENCES])
        batched = onnx_text(sess[k], tok, SENTENCES)
        assert single.shape[1] == 512
        c1, c2 = cos_rows(single, ref), cos_rows(batched, ref)
        res["text_parity"][k] = {"single_cos": c1.round(6).tolist(), "batched_cos": c2.round(6).tolist(),
                                 "min": float(min(c1.min(), c2.min())), "mean": float(np.r_[c1, c2].mean())}
        print(f"  {k}: batch1 min {c1.min():.6f} mean {c1.mean():.6f} | padded batch min {c2.min():.6f} "
              f"mean {c2.mean():.6f}")

    # ---- data
    print("\n[data] loading Flickr8k-Turkish test and XM3600 ...")
    fl = ev.load_test_data()
    xm = xm3600.load_xm3600(with_images=True)
    test_mask = xm3600.split_masks(xm["ids"])["test"]
    xm_images = [im for im, keep in zip(xm["images"], test_mask) if keep]
    xm_tr = xm3600.subset(xm["tr"], test_mask)

    # ---- 2. image parity (+ preprocessing check)
    sample = fl["images"][:64]
    hf_pix = st_img[0].processor(images=sample, return_tensors="np")["pixel_values"]
    my_pix = np.stack([clip_preprocess(im) for im in sample])
    pix_diff = np.abs(hf_pix - my_pix)
    ref = st_img.encode(sample, convert_to_numpy=True)
    res["image_parity"] = {"n_images": len(sample), "preprocess_max_abs_diff": float(pix_diff.max()),
                           "preprocess_mean_abs_diff": float(pix_diff.mean())}
    print(f"\n[image parity] preprocessing vs CLIPProcessor: max |diff| {pix_diff.max():.5f}, "
          f"mean {pix_diff.mean():.6f}")
    for k in ("image_encoder_fp32", "image_encoder_int8"):
        c = cos_rows(onnx_images(sess[k], sample), ref)
        res["image_parity"][k] = {"min": float(c.min()), "mean": float(c.mean())}
        print(f"  {k}: min {c.min():.6f} mean {c.mean():.6f}")

    # ---- PC CPU timing (indicative only)
    t = {}
    for k in ("image_encoder_fp32", "image_encoder_int8"):
        x = clip_preprocess(sample[0])[None]
        sess[k].run(None, {"pixel_values": x})
        t0 = time.perf_counter()
        for im in sample[:32]:
            sess[k].run(None, {"pixel_values": clip_preprocess(im)[None]})
        t[k] = (time.perf_counter() - t0) / 32 * 1000
    for k in ("text_encoder_fp32", "text_encoder_int8"):
        onnx_text(sess[k], tok, [SENTENCES[1]])
        t0 = time.perf_counter()
        for s in SENTENCES[:8]:
            onnx_text(sess[k], tok, [s])
        t[k] = (time.perf_counter() - t0) / 8 * 1000
    res["pc_cpu_ms_per_item_batch1"] = {k: round(v, 1) for k, v in t.items()}
    print("\n[PC CPU, batch 1, ms/item incl. preprocessing/tokenization] "
          + ", ".join(f"{k} {v:.1f}" for k, v in t.items()))

    # ---- 3. retrieval
    res["retrieval"] = {}
    for bench, images, (caps, gt) in (("flickr8k_test", fl["images"], fl["tr"]),
                                       ("xm3600_test", xm_images, xm_tr)):
        print(f"\n### {bench}: {len(images)} images, {len(caps)} TR queries")
        img = {
            "pt": cached(f"par_{bench}_img_pt.npy", lambda: st_img.encode(images, batch_size=64, convert_to_numpy=True)),
            "fp32": cached(f"par_{bench}_img_fp32.npy", lambda: onnx_images(sess["image_encoder_fp32"], images)),
            "int8": cached(f"par_{bench}_img_int8.npy", lambda: onnx_images(sess["image_encoder_int8"], images)),
        }
        txt = {
            "pt": st_text.encode(caps, batch_size=128, convert_to_numpy=True),
            "fp32": onnx_text(sess["text_encoder_fp32"], tok, caps),
            "int8": onnx_text(sess["text_encoder_int8"], tok, caps),
        }
        img = {k: ev.l2n(v.astype(np.float32)) for k, v in img.items()}
        txt = {k: ev.l2n(v.astype(np.float32)) for k, v in txt.items()}
        setups = {"pytorch": ("pt", "pt"), "onnx_fp32": ("fp32", "fp32"), "onnx_int8": ("int8", "int8"),
                  "int8_text_fp32_image": ("int8", "fp32"), "fp32_text_int8_image": ("fp32", "int8")}
        r = {name: cm.ranks(txt[a], img[b], gt) for name, (a, b) in setups.items()}
        out = {name: cm.metrics_from_ranks(v) for name, v in r.items()}
        out["vector_cos_vs_pytorch"] = {
            "image_fp32_mean": float((img["fp32"] * img["pt"]).sum(1).mean()),
            "image_int8_mean": float((img["int8"] * img["pt"]).sum(1).mean()),
            "image_int8_min": float((img["int8"] * img["pt"]).sum(1).min()),
            "text_fp32_mean": float((txt["fp32"] * txt["pt"]).sum(1).mean()),
            "text_int8_mean": float((txt["int8"] * txt["pt"]).sum(1).mean()),
            "text_int8_min": float((txt["int8"] * txt["pt"]).sum(1).min()),
        }
        out["int8_minus_pytorch"] = cm.paired_bootstrap(r["onnx_int8"], r["pytorch"], gt, n_boot=args.n_boot)
        res["retrieval"][bench] = out
        print("| Setup | R@1 | R@5 | R@10 | MRR |\n|---|---|---|---|---|")
        for name in setups:
            m = out[name]
            print(f"| {name} | {m['R@1']:.2f} | {m['R@5']:.2f} | {m['R@10']:.2f} | {m['MRR']:.2f} |")
        print("  cos vs pytorch:", {k: round(v, 5) for k, v in out["vector_cos_vs_pytorch"].items()})
        print("  int8 - pytorch:", json.dumps(out["int8_minus_pytorch"]))

    p = ev.OUT_DIR / "verify_parity.json"
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
