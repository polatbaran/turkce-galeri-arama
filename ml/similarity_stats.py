"""Similarity score statistics on the XM3600 test part (2,600 images, Turkish queries, selected model).

Reports what cosine values mean in practice: score of the matching photo, of a random photo and of the
top-ranked photo, plus Recall@30 (the app shows 30 results). Uses the cached image vectors.
"""

import json

import numpy as np
from sentence_transformers import SentenceTransformer

import compare_methods as cm
import eval_retrieval as ev
import xm3600

RUN = "models/finetuned/distill_ep10_lr2e-05_bs64_corpus-coco_100000+cc_100000_spe500_sel-xm/best"

xm = xm3600.load_xm3600(with_images=False)
keep = xm3600.split_masks(xm["ids"])["test"]
img = np.load(ev.CACHE_DIR / "img_emb_clip_vitb32_xm3600.npy")[keep]
caps, gt = xm3600.subset(xm["tr"], keep)
txt = cm.enc_texts(SentenceTransformer(RUN), caps)
sim = txt @ img.T
r = cm.ranks(txt, img, gt)
match = sim[np.arange(len(gt)), gt]
other = sim[np.arange(len(gt)), (gt + np.random.default_rng(0).integers(1, len(img), len(gt))) % len(img)]


def q(x):
    return {"mean": round(float(x.mean()), 3), **{f"p{p}": round(float(np.percentile(x, p)), 3) for p in (5, 50, 95)}}


out = {"n_images": len(img), "n_queries": len(gt), "metrics": cm.metrics_from_ranks(r),
       "R@30": float((r < 30).mean() * 100), "matching": q(match), "random": q(other), "top1": q(sim.max(1)),
       "top1_correct": q(sim.max(1)[r == 0]), "top1_wrong": q(sim.max(1)[r > 0]), "max_overall": float(sim.max())}
(ev.OUT_DIR / "similarity_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=1))
