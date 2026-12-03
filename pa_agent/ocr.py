"""OCR: render each PDF page and run Tesseract. Also exposes page images for vision LLMs."""
from __future__ import annotations

import base64
import io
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


@lru_cache(maxsize=512)
def ocr_pdf(pdf_path: str, preprocess: bool = True) -> str:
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
