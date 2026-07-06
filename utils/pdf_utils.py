"""
Handles turning an uploaded file (PDF or raster image) into a list of
page images saved to disk as PNG files. This is the only place PDF
parsing happens.
"""

import os
from pdf2image import convert_from_path
from PIL import Image

PDF_DPI = 300  # high DPI keeps curve detail sharp for tracing/OCR

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def is_pdf(filename: str) -> bool:
    return filename.lower().endswith(".pdf")


def is_supported_image(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in IMAGE_EXTENSIONS


def load_pages(input_path: str, output_dir: str) -> list:
    """
    Converts the uploaded file into one or more page PNG images.

    Returns a list of dicts: [{"page": 1, "path": "...", "width": w, "height": h}, ...]
    """
    os.makedirs(output_dir, exist_ok=True)
    pages = []

    if is_pdf(input_path):
        pil_pages = convert_from_path(input_path, dpi=PDF_DPI)
        for i, pil_img in enumerate(pil_pages, start=1):
            page_path = os.path.join(output_dir, f"page_{i}.png")
            pil_img.convert("RGB").save(page_path, "PNG")
            pages.append({
                "page": i,
                "path": page_path,
                "width": pil_img.width,
                "height": pil_img.height,
            })
    else:
        pil_img = Image.open(input_path).convert("RGB")
        page_path = os.path.join(output_dir, "page_1.png")
        pil_img.save(page_path, "PNG")
        pages.append({
            "page": 1,
            "path": page_path,
            "width": pil_img.width,
            "height": pil_img.height,
        })

    return pages
