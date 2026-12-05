"""Build a general-domain (EN, TR) caption corpus for distillation by machine-translating English captions offline.

The translator only produces *training data* on the PC; it is never shipped in the app.

Sources (text only, no images are downloaded):
  coco : sentence-transformers/coco-captions (MS-COCO human captions; caption1/caption2 columns, deduplicated)
  cc   : google-research-datasets/conceptual_captions, config `unlabeled` (web alt-text derived captions)

Output: ml/cache/corpus_<source>_<n>.jsonl, one {"en": ..., "tr": ...} per line. Resumable: already translated
lines are kept and translation continues from there.

Usage:
  python ml/build_tr_corpus.py --source coco --n 100000
  python ml/build_tr_corpus.py --source cc --n 100000
  python ml/build_tr_corpus.py --source coco --n 2000 --benchmark     # speed test only, nothing saved
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time

import torch
from datasets import load_dataset
from transformers import MarianMTModel, MarianTokenizer

import eval_retrieval as ev

EN_TR_MODEL = "Helsinki-NLP/opus-mt-tc-big-en-tr"   # EN->TR (CC-BY-4.0). NOT ev.TRANSLATOR_MODEL, which is TR->EN.


def clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)      # "snow ." -> "snow."
    return s


def load_source(source: str) -> list[str]:
    if source == "coco":
        ds = load_dataset("sentence-transformers/coco-captions", "pair", split="train")
        caps = list(ds["caption1"]) + list(ds["caption2"])   # datasets>=5 returns Column objects
    elif source == "cc":
        ds = load_dataset("google-research-datasets/conceptual_captions", "unlabeled", split="train")
        caps = list(ds["caption"])
    else:
        raise ValueError(source)
    seen, out = set(), []
    for c in caps:
        c = clean(c or "")
        if 3 <= len(c.split()) <= 40 and c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["coco", "cc"], required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()

    caps = load_source(args.source)
    print(f"[{args.source}] {len(caps)} unique captions after cleaning")
    random.Random(args.seed).shuffle(caps)
    caps = caps[:args.n]

    out_path = ev.CACHE_DIR / f"corpus_{args.source}_{args.n}.jsonl"
    done = 0
    if out_path.exists() and not args.benchmark:
        done = sum(1 for _ in out_path.open(encoding="utf-8"))
        print(f"resuming: {done} already translated")
    todo = caps[done:]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = MarianTokenizer.from_pretrained(EN_TR_MODEL)
    model = MarianMTModel.from_pretrained(EN_TR_MODEL).to(dev).eval()
    if dev == "cuda":
        model = model.half()

    ev.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = None if args.benchmark else out_path.open("a", encoding="utf-8")
    t0, n_done = time.perf_counter(), 0
    chunk = args.bs * 16
    with torch.inference_mode():
        for s in range(0, len(todo), chunk):
            block = todo[s:s + chunk]
            order = sorted(range(len(block)), key=lambda i: len(block[i]))      # length bucketing for speed
            tr = [None] * len(block)
            for b in range(0, len(order), args.bs):
                idx = order[b:b + args.bs]
                enc = tok([block[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=128).to(dev)
                gen = model.generate(**enc, num_beams=args.beams, max_new_tokens=128)
                for i, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                    tr[i] = t
            if f:
                for en, t in zip(block, tr):
                    f.write(json.dumps({"en": en, "tr": t}, ensure_ascii=False) + "\n")
                f.flush()
            n_done += len(block)
            rate = n_done / (time.perf_counter() - t0)
            print(f"  {done + n_done}/{len(caps)}  {rate:.1f} sent/s  eta {(len(todo) - n_done) / rate / 60:.1f} min",
                  flush=True)
            if args.benchmark:
                for en, t in list(zip(block, tr))[:5]:
                    print("   EN:", en, "\n   TR:", t)
                break
    if f:
        f.close()
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
