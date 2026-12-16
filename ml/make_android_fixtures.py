"""Reference data for the Android app's JVM unit tests.

Writes
  models/tokenizer/vocab.txt                         WordPiece vocabulary, one token per line, line index = id
                                                     (copied into the app's assets at build time; git-ignored)
  android/app/src/test/resources/tokenizer_cases.json  sentences and the token ids of the Python tokenizer
  android/app/src/test/resources/preprocess/*.png     small synthetic test images (PNG: lossless, so JVM and PIL
                                                     decode the same pixels; generated here, no dataset photos)
  android/app/src/test/resources/preprocess/*.f32     expected CLIP input tensor (3x224x224 float32, little endian)
                                                     from ml/verify_parity.py's clip_preprocess (PIL bicubic)

Usage: python ml/make_android_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoTokenizer

from verify_parity import MAX_LEN, clip_preprocess

ROOT = Path(__file__).resolve().parent.parent
TOK_DIR = ROOT / "models" / "tokenizer"
RES = ROOT / "android" / "app" / "src" / "test" / "resources"

SENTENCES = [
    "Köpek.",
    "Sahilde gün batımını izleyen iki kişi.",
    "KIRMIZI ŞAPKALI ÇOCUK, İSTANBUL'DA ÖĞLE YEMEĞİ YİYOR!",
    "Işıklar, ığdır, ılık, iğne: İi Iı harfleri.",
    "Doğum günü pastasının üzerindeki mumları üfleyen gözlüklü bir çocuk.",
    "3 kedi ve 2 köpek 1990'larda çekilmiş bir fotoğrafta.",
    "e-posta: deneme@ornek.com — fiyat 250,50 TL (indirimli) #kampanya",
    "  çok   boşluklu\tsekmeli\ncümle  ",
    "Emoji 😀 ve semboller ★ ♥ ile.",
    "日本の桜と富士山",
    "Café naïve résumé coöperate",
    "Antidisestablishmentarianism supercalifragilisticexpialidocious",
    "A man riding a bicycle on a city street.",
    "",
    " ".join(["Parkta yürüyen insanlar, bisiklet süren çocuklar ve bankta oturan yaşlılar."] * 12),
]


def synthetic_image(w: int, h: int, seed: int) -> Image.Image:
    """Photo-like test pattern: smooth colour gradients, hard-edged shapes, fine stripes and noise.

    Gradients test the interpolation weights, edges and stripes test the bicubic overshoot and clamping,
    noise makes every pixel distinct. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / (w - 1), y / (h - 1)
    img = np.stack([255 * u, 255 * v, 255 * (1 - u) * (0.5 + 0.5 * np.sin(6 * v))], axis=-1)
    for _ in range(6):  # filled discs and rectangles with random colours
        c = rng.integers(0, 256, 3)
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.05, 0.25) * min(w, h)
        if rng.random() < 0.5:
            img[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = c
        else:
            img[(abs(x - cx) < r) & (abs(y - cy) < r / 2)] = c
    stripes = (y > 0.8 * h) & ((x.astype(int) // 2) % 2 == 0)  # 2-pixel black/white stripes along the bottom
    img[stripes] = 255
    img[(y > 0.8 * h) & ~stripes] = 0
    img += rng.normal(0, 8, img.shape)
    return Image.fromarray(np.clip(np.rint(img), 0, 255).astype(np.uint8), "RGB")


def main():
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR))
    vocab = tok.get_vocab()
    inv = sorted(vocab.items(), key=lambda kv: kv[1])
    assert [i for _, i in inv] == list(range(len(inv))), "vocab ids are not contiguous"
    (TOK_DIR / "vocab.txt").write_text("\n".join(t for t, _ in inv) + "\n", encoding="utf-8")
    print(f"vocab.txt: {len(inv)} tokens")

    RES.mkdir(parents=True, exist_ok=True)
    cases = [{"text": s, "ids": tok(s, truncation=True, max_length=MAX_LEN)["input_ids"]} for s in SENTENCES]
    (RES / "tokenizer_cases.json").write_text(json.dumps({"max_length": MAX_LEN, "cases": cases},
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"tokenizer_cases.json: {len(cases)} cases, lengths {[len(c['ids']) for c in cases]}")

    # preprocessing fixtures: synthetic images in landscape, portrait and larger landscape sizes
    pre = RES / "preprocess"
    pre.mkdir(exist_ok=True)
    for k, (w, h) in enumerate([(500, 333), (333, 500), (640, 427)]):
        img = synthetic_image(w, h, seed=k)
        img.save(pre / f"img{k}.png")
        x = clip_preprocess(Image.open(pre / f"img{k}.png"))
        x.astype("<f4").tofile(pre / f"img{k}.f32")
        print(f"preprocess img{k}: {img.size} -> {x.shape}")


if __name__ == "__main__":
    main()
