"""OCR: render each PDF page and run Tesseract. Also exposes page images for vision LLMs."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image, ImageOps


def page_images(pdf_path: str | Path, dpi: int = 200) -> list[Image.Image]:
    doc = pymupdf.open(str(pdf_path))
    out = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        out.append(Image.frombytes("L", (pix.width, pix.height), pix.samples))
    return out


def _preprocess(img: Image.Image) -> Image.Image:
    """Cheap cleanup that helps Tesseract on fax-like pages: median filter + autocontrast."""
    from PIL import ImageFilter
    img = img.filter(ImageFilter.MedianFilter(3))
    return ImageOps.autocontrast(img)


# Precomputed OCR for the bundled sample referrals, keyed by the PDF's SHA-1 so a regenerated PDF misses.
# Tesseract on a free-tier host takes ~25 s a page; the cache makes the hosted demo answer in seconds.
# Rebuild with: python -m pa_agent.ocr
CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "ocr_cache.json"


@lru_cache(maxsize=1)
def _cache() -> dict:
    return json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}


def _sha(pdf_path: str) -> str:
    return hashlib.sha1(Path(pdf_path).read_bytes()).hexdigest()


@lru_cache(maxsize=512)
def ocr_pdf(pdf_path: str, preprocess: bool = True) -> str:
    if preprocess and (hit := _cache().get(_sha(pdf_path))):
        return hit["text"]
    texts = []
    for img in page_images(pdf_path, dpi=300):
        if preprocess:
            img = _preprocess(img)
        texts.append(pytesseract.image_to_string(img, config="--psm 4"))
    return "\n".join(texts)


def pdf_as_image_blocks(pdf_path: str | Path) -> list[dict]:
    """Anthropic image content blocks (PNG, base64) for vision-based extraction."""
    blocks = []
    for img in page_images(pdf_path, dpi=150):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                   "data": base64.b64encode(buf.getvalue()).decode()}})
    return blocks


@lru_cache(maxsize=512)
def ocr_words(pdf_path: str) -> tuple[tuple[str, float, float, float, float], ...]:
    """Word boxes on page 1 as (text, x, y, w, h) in fractions of the page size, for UI highlighting."""
    if hit := _cache().get(_sha(pdf_path)):
        return tuple(tuple(w) for w in hit["words"])
    img = _preprocess(page_images(pdf_path, dpi=300)[0])
    d = pytesseract.image_to_data(img, config="--psm 4", output_type=pytesseract.Output.DICT)
    W, H = img.size
    return tuple((t, d["left"][i] / W, d["top"][i] / H, d["width"][i] / W, d["height"][i] / H)
                 for i, t in enumerate(d["text"]) if t.strip())


def build_cache(pdf_dir: str | Path = CACHE_PATH.parent / "referrals") -> None:
    _cache.cache_clear()
    if CACHE_PATH.exists():
        CACHE_PATH.unlink()
    out = {}
    for p in sorted(Path(pdf_dir).glob("*.pdf")):
        words = [[t, round(x, 5), round(y, 5), round(w, 5), round(h, 5)] for t, x, y, w, h in ocr_words(str(p))]
        out[_sha(str(p))] = {"doc": p.stem, "text": ocr_pdf(str(p)), "words": words}
    CACHE_PATH.write_text(json.dumps(out, separators=(",", ":")))
    print(f"cached OCR for {len(out)} PDFs -> {CACHE_PATH} ({CACHE_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_cache()
