"""
Runs EasyOCR over a page image once, then classifies the detected text
into: graph title, x-axis tick labels, y-axis tick labels, axis unit
labels, and "other" (legend/base-conditions/revision-table text etc).

Everything detected is returned so the frontend can let the user
correct any misread digits before calibration is finalized - OCR on
scanned engineering drawings is rarely perfect.
"""

import re

import easyocr
import numpy as np

_READER = None


def get_reader():
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(["en"], gpu=False)
    return _READER


_NUMERIC_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _clean_numeric(text: str):
    """Attempts to coerce an OCR string into a float, fixing common misreads."""
    cleaned = text.strip()
    cleaned = cleaned.replace(",", ".").replace("O", "0").replace("o", "0")
    cleaned = cleaned.replace("S", "5").replace("l", "1").replace("I", "1")
    cleaned = re.sub(r"[^0-9\.\-]", "", cleaned)
    if not cleaned or cleaned in {"-", "."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def detect_text(image_bgr: np.ndarray) -> list:
    """
    Returns a list of dicts: {"text": str, "box": (x_min,y_min,x_max,y_max), "confidence": float}
    """
    reader = get_reader()
    results = reader.readtext(image_bgr)
    detections = []
    for box, text, conf in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        detections.append({
            "text": text,
            "box": (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
            "confidence": float(conf),
        })
    return detections


def classify_axis_labels(detections: list, plot_bbox: tuple) -> dict:
    """
    Splits OCR detections into x-axis ticks, y-axis ticks, a title
    guess, and everything else, using the plot bounding box
    (x_min, y_min, x_max, y_max) - the rectangle formed by the outer
    grid lines - as the reference frame.

    x-axis tick labels sit below the plot; y-axis tick labels sit to
    the left of the plot. Only numeric-looking text is kept as a tick
    candidate.
    """
    px_min, py_min, px_max, py_max = plot_bbox
    margin = 0.15 * (py_max - py_min)

    x_ticks, y_ticks, title_candidates, other = [], [], [], []

    for det in detections:
        bx_min, by_min, bx_max, by_max = det["box"]
        cx = (bx_min + bx_max) / 2
        cy = (by_min + by_max) / 2
        value = _clean_numeric(det["text"])

        below_plot = cy > py_max
        left_of_plot = cx < px_min
        above_plot = cy < py_min - margin

        if value is not None and below_plot:
            x_ticks.append({"pixel_x": cx, "value": value, "text": det["text"], "box": det["box"]})
        elif value is not None and left_of_plot:
            y_ticks.append({"pixel_y": cy, "value": value, "text": det["text"], "box": det["box"]})
        elif above_plot:
            title_candidates.append(det)
        else:
            other.append(det)

    x_ticks.sort(key=lambda d: d["pixel_x"])
    y_ticks.sort(key=lambda d: d["pixel_y"])
    title = max(title_candidates, key=lambda d: len(d["text"]))["text"] if title_candidates else ""

    return {
        "title": title,
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
        "other": other,
    }


def all_text_boxes(detections: list) -> list:
    """Convenience helper: flat list of bounding boxes for masking out text."""
    return [det["box"] for det in detections]


def estimate_plot_bbox(image_shape: tuple, ink_mask: np.ndarray) -> tuple:
    """
    Rough estimate of the plot area (the rectangle enclosed by the
    outer grid lines) based on the extent of long straight lines in the
    mask. Used only to decide which OCR text belongs to axis ticks;
    the actual axis calibration comes from user-confirmed tick values.
    """
    import cv2
    h, w = image_shape[:2]
    lines = cv2.HoughLinesP(ink_mask, 1, np.pi / 180, threshold=120,
                             minLineLength=int(0.3 * min(h, w)), maxLineGap=8)
    if lines is None:
        return (int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.9 * h))

    xs, ys = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        xs.extend([x1, x2])
        ys.extend([y1, y2])

    return (min(xs), min(ys), max(xs), max(ys))
