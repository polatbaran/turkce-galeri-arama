"""What an English-only CLIP text encoder does with untranslated Turkish queries.

PicQuery (a similar open-source app) feeds the query to an English CLIP text encoder and translates only Chinese
(ML Kit, zh->en); a Turkish query therefore reaches the English model as-is. This measures that setup with
OpenAI CLIP ViT-B/32 (PicQuery itself uses MobileCLIP; the model differs, the setup is the same).

Image vectors: the PyTorch caches written by ml/verify_parity.py.
Usage: python ml/eval_english_clip_tr.py
"""

from __future__ import annotations

import json

import numpy as np
from sentence_transformers import SentenceTransformer

import compare_methods as cm
import eval_retrieval as ev
import xm3600


def main():
    clip = SentenceTransformer(ev.IMAGE_MODEL, device="cuda")
    fl = ev.load_test_data()
    xm = xm3600.load_xm3600(with_images=False)
    xm_tr = xm3600.subset(xm["tr"], xm3600.split_masks(xm["ids"])["test"])
    res = {}
    for bench, (caps, gt) in (("flickr8k_test", fl["tr"]), ("xm3600_test", xm_tr)):
        img = ev.l2n(np.load(ev.CACHE_DIR / f"par_{bench}_img_pt.npy").astype(np.float32))
        txt = ev.l2n(clip.encode(caps, batch_size=256, convert_to_numpy=True).astype(np.float32))
        res[bench] = cm.metrics_from_ranks(cm.ranks(txt, img, gt))
        m = res[bench]
        print(f"{bench}: English CLIP text encoder, raw Turkish queries ({len(caps)}): R@1 {m['R@1']:.2f} "
              f"R@5 {m['R@5']:.2f} R@10 {m['R@10']:.2f} MRR {m['MRR']:.2f}")
    (ev.OUT_DIR / "english_clip_raw_tr.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
