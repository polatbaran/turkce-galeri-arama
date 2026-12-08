"""Export the two encoders to ONNX (float32).

Text:  fine-tuned multilingual student (DistilBERT -> mean pooling -> Dense 768->512, no bias).
       Inputs  input_ids, attention_mask  [batch, seq] int64
       Output  text_embeds [batch, 512] float32 (not normalized; the app L2-normalizes)
Image: OpenAI CLIP ViT-B/32 vision tower + visual projection.
       Input   pixel_values [batch, 3, 224, 224] float32 (CLIP preprocessing, NCHW)
       Output  image_embeds [batch, 512] float32 (not normalized)

Pooling and Dense are inside the text graph: the output must be 512-d, never 768.
Before exporting, each wrapper is checked against SentenceTransformer.encode on a few inputs.

Usage: python ml/export_onnx.py [--text-model PATH] [--out-dir models]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEXT_MODEL = ROOT / "models/finetuned/distill_ep10_lr2e-05_bs64_corpus-coco_100000+cc_100000_spe500_sel-xm/best"
IMAGE_MODEL = "clip-ViT-B-32"
OPSET = 17

SENTENCES = [
    "Sahilde gün batımını izleyen iki kişi.",
    "Kırmızı bir top ile oynayan küçük kahverengi köpek.",
    "Karla kaplı dağların önünde bir göl.",
    "Doğum günü pastasının üzerindeki mumlar.",
    "A man riding a bicycle on a city street.",
]


def find_module(root: nn.Module, cls_name: str) -> nn.Module:
    for m in root.modules():
        if type(m).__name__ == cls_name:
            return m
    raise RuntimeError(f"{cls_name} not found")


class TextEncoder(nn.Module):
    def __init__(self, st: SentenceTransformer):
        super().__init__()
        self.bert = find_module(st[0], "DistilBertModel")
        dense = st[2]
        self.proj = dense.linear  # Linear(768, 512, bias=False)
        assert self.proj.bias is None and tuple(self.proj.weight.shape) == (512, 768)

    def forward(self, input_ids, attention_mask):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.proj(pooled)


class ImageEncoder(nn.Module):
    def __init__(self, st: SentenceTransformer):
        super().__init__()
        clip = find_module(st[0], "CLIPModel") if type(st[0]).__name__ != "CLIPModel" else st[0]
        hf = next(m for m in clip.modules() if hasattr(m, "vision_model") and hasattr(m, "visual_projection"))
        self.vision = hf.vision_model
        self.proj = hf.visual_projection

    def forward(self, pixel_values):
        return self.proj(self.vision(pixel_values=pixel_values).pooler_output)


def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-model", default=str(DEFAULT_TEXT_MODEL))
    ap.add_argument("--out-dir", default=str(ROOT / "models"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    # ---------------- text
    st_text = SentenceTransformer(args.text_model, device="cpu", model_kwargs={"attn_implementation": "eager"})
    st_text.eval()
    tok = st_text.tokenizer
    enc = TextEncoder(st_text).eval()
    batch = tok(SENTENCES, padding=True, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        mine = enc(batch["input_ids"], batch["attention_mask"]).numpy()
    ref = st_text.encode(SENTENCES, convert_to_numpy=True)
    c = cos(mine, ref)
    print(f"[text] wrapper vs SentenceTransformer: min cos {c.min():.6f}, out dim {mine.shape[1]}")
    assert mine.shape[1] == 512 and c.min() > 0.9999

    text_path = out / "text_encoder_fp32.onnx"
    torch.onnx.export(
        enc, (batch["input_ids"], batch["attention_mask"]), str(text_path),
        input_names=["input_ids", "attention_mask"], output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "text_embeds": {0: "batch"}},
        opset_version=OPSET, dynamo=False,
    )
    tok_dir = out / "tokenizer"
    tok.save_pretrained(str(tok_dir))
    print(f"[text] saved {text_path} ({text_path.stat().st_size / 2**20:.1f} MiB), tokenizer -> {tok_dir}")

    # ---------------- image
    st_img = SentenceTransformer(IMAGE_MODEL, device="cpu", model_kwargs={"attn_implementation": "eager"})
    st_img.eval()
    ienc = ImageEncoder(st_img).eval()
    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (300 + 40 * i, 400, 3), dtype=np.uint8)) for i in range(3)]
    ref = st_img.encode(imgs, convert_to_numpy=True)
    processor = st_img[0].processor  # HF CLIPProcessor: resize 224 bicubic, center crop, CLIP mean/std
    pix = processor(images=imgs, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        mine = ienc(pix).numpy()
    c = cos(mine, ref)
    print(f"[image] wrapper vs SentenceTransformer: min cos {c.min():.6f}, out dim {mine.shape[1]}")
    assert mine.shape[1] == 512 and c.min() > 0.9999

    img_path = out / "image_encoder_fp32.onnx"
    torch.onnx.export(
        ienc, (pix,), str(img_path),
        input_names=["pixel_values"], output_names=["image_embeds"],
        dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        opset_version=OPSET, dynamo=False,
    )
    print(f"[image] saved {img_path} ({img_path.stat().st_size / 2**20:.1f} MiB)")

    meta = {"text_model": os.path.relpath(args.text_model, ROOT), "image_model": IMAGE_MODEL, "opset": OPSET,
            "torch": torch.__version__}
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
