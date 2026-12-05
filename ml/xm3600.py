"""Crossmodal-3600 (XM3600) loading and the fixed validation/test split used across the project.

Source: floschne/xm3600 on the Hugging Face Hub. Only the `tr` and `en` parquet files are loaded
(the full repo has 36 languages, ~6.6 GB). 3,600 Open Images photos from 36 regions; captions written by
native speakers of each language.

Split (by image, never by caption): a seeded permutation of the image ids; the first N_VAL images form the
validation part (used for model selection), the rest the test part (reported once). Neither part is ever used
for training.
"""

from __future__ import annotations

import io

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image

XM_DATASET = "floschne/xm3600"
SPLIT_SEED = 0
N_VAL = 1000


def load_xm3600(with_images: bool = True):
    """Images (optional) plus TR and EN caption sets, joined by image_id, ordered as in the `tr` file."""
    # hf_hub_download returns the cached local file (works with HF_HUB_OFFLINE=1 once downloaded)
    path = {lang: hf_hub_download(XM_DATASET, f"data/{lang}-00000-of-00001.parquet", repo_type="dataset")
            for lang in ("tr", "en")}
    tr = load_dataset("parquet", data_files=path["tr"], split="train")
    en = load_dataset("parquet", data_files=path["en"], split="train").remove_columns(["image"])
    en_caps_by_id = {r["image_id"]: r["captions"] for r in en}
    if not with_images:
        tr = tr.remove_columns(["image"])

    images, ids = [], []
    tr_caps, tr_gt, en_caps, en_gt = [], [], [], []
    for r in tr:
        if r["image_id"] not in en_caps_by_id:
            continue
        idx = len(ids)
        ids.append(r["image_id"])
        if with_images:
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


def split_masks(ids: list[str]) -> dict[str, np.ndarray]:
    """Boolean masks over the gallery for the fixed val/test split (depends only on the sorted id list)."""
    order = np.random.default_rng(SPLIT_SEED).permutation(sorted(ids))
    val_ids = set(order[:N_VAL])
    val = np.array([i in val_ids for i in ids])
    return {"val": val, "test": ~val}


def subset(caps_gt, keep_mask: np.ndarray):
    """Keep queries whose target image is kept; re-index targets to the reduced gallery."""
    caps, gt = caps_gt
    new_index = np.cumsum(keep_mask) - 1
    sel = keep_mask[gt]
    return [c for c, s in zip(caps, sel) if s], new_index[gt[sel]]
