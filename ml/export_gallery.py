"""Write the XM3600 test-part photos as JPEG files (original bytes, no re-encoding) for loading into the
emulator/phone gallery, plus a manifest with each file's Turkish captions (for checking app results by hand).

Usage: python ml/export_gallery.py OUT_DIR [--n N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

import xm3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=0, help="first N test images (0 = all 2,600)")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    path = hf_hub_download(xm3600.XM_DATASET, "data/tr-00000-of-00001.parquet", repo_type="dataset")
    tr = load_dataset("parquet", data_files=path, split="train")
    ids = list(tr["image_id"])
    test = xm3600.split_masks(ids)["test"]
    manifest = []
    for row, keep in zip(tr, test):
        if not keep:
            continue
        if args.n and len(manifest) >= args.n:
            break
        name = f"xm_{row['image_id']}.jpg"
        (out / name).write_bytes(row["image"]["bytes"])
        manifest.append({"file": name, "captions_tr": [c for c in row["captions"] if c and c.strip()]})
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(manifest)} images -> {out}")


if __name__ == "__main__":
    main()
