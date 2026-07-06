"""
Preprocessing pipeline that turns a raw engineering-graph image into a
clean binary "ink mask" containing (as much as possible) only curve
pixels - with grid lines, axis lines, tick marks and text suppressed.

Every function operates on numpy arrays (OpenCV convention: BGR / gray).
"""

import cv2
import numpy as np


def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    # Light Gaussian blur — avoids destroying thin strokes the way
    # fastNlMeansDenoising can at high DPI.
    return cv2.GaussianBlur(gray, (3, 3), 0)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    """
    Adaptive threshold tuned for scanned line-drawings: dark ink on a
    light background. Returns a mask where ink pixels = 255.
    """
    h, w = gray.shape
    # block size scales with image size but stays odd and >= 11
    block_size = max(11, (min(h, w) // 60) | 1)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        4,
    )
    return binary


def detect_grid_and_axis_lines(binary: np.ndarray,
                                angle_tol_deg: float = 1.5,
                                thickness: int = 5) -> np.ndarray:
    """
    Detects ONLY very long, nearly-horizontal or nearly-vertical lines
    (axis borders, major grid lines). Uses a strict minimum length
    (65 % of the shorter image dimension) so short curve segments are
    never mistakenly removed.

    angle_tol_deg is kept tight (1.5°) so diagonal curves are safe.
    """
    h, w = binary.shape
    # Only lines longer than 65 % of the shorter side qualify as grid/axis
    min_len = int(0.65 * min(h, w))
    lines = cv2.HoughLinesP(
        binary, 1, np.pi / 180,
        threshold=150,
        minLineLength=min_len,
        maxLineGap=6,
    )

    mask = np.zeros_like(binary)
    if lines is None:
        return mask

    for x1, y1, x2, y2 in lines[:, 0]:
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
        is_horizontal = angle <= angle_tol_deg or angle >= 180 - angle_tol_deg
        is_vertical   = abs(angle - 90) <= angle_tol_deg
        if is_horizontal or is_vertical:
            cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=thickness)

    return mask


def remove_grid_by_inpainting(gray: np.ndarray, grid_mask: np.ndarray) -> np.ndarray:
    """
    Removes grid/axis lines by inpainting the grayscale image rather
    than punching holes in the binary mask. Curves that cross grid lines
    survive intact because inpainting reconstructs the gap from the
    surrounding ink on both sides.
    """
    if grid_mask.sum() == 0:
        return gray
    return cv2.inpaint(gray, grid_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


def remove_text_regions(binary: np.ndarray, text_boxes: list) -> np.ndarray:
    """
    Blanks out rectangular regions where OCR found text.
    text_boxes: list of (x_min, y_min, x_max, y_max) in pixel coords.
    """
    out = binary.copy()
    for (x_min, y_min, x_max, y_max) in text_boxes:
        pad = 3
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(out.shape[1], x_max + pad)
        y_max = min(out.shape[0], y_max + pad)
        out[y_min:y_max, x_min:x_max] = 0
    return out


def remove_markers(binary: np.ndarray, max_marker_area: int = 80) -> np.ndarray:
    """
    Removes tiny isolated blobs (speckle, dust) but NOT anything that
    could be part of a curve stroke. Threshold is conservative:
    only blobs smaller than 80px² with a very compact shape are removed.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = binary.copy()
    for c in contours:
        area = cv2.contourArea(c)
        if area == 0 or area > max_marker_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        fill_ratio = area / float(w * h + 1e-6)
        aspect = max(w, h) / float(min(w, h) + 1e-6)
        # Only remove very compact, nearly-square tiny blobs
        if fill_ratio > 0.70 and aspect < 1.5:
            cv2.drawContours(out, [c], -1, 0, thickness=-1)
    return out


def bridge_dashed_lines(binary: np.ndarray, kernel_len: int = 9) -> np.ndarray:
    """
    Closes small gaps in dashed/dotted curves so they form one connected
    component for skeletonization.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_len, kernel_len))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def build_ink_mask(image_bgr: np.ndarray, text_boxes: list,
                   dashed: bool = True) -> np.ndarray:
    """
    Full pipeline: raw colour image -> clean binary mask ready for
    skeletonization + tracing.

    Key design choices:
    - Grid/axis lines removed by inpainting (not binary punch-out) so
      curves survive intersections intact.
    - No morphological OPEN step — that was erasing thin strokes.
    - Hough min-length set to 65 % of image so short curve segments
      are never mistaken for grid lines.
    """
    gray = to_gray(image_bgr)
    gray = denoise(gray)
    gray = enhance_contrast(gray)

    prelim_binary = binarize(gray)
    grid_mask = detect_grid_and_axis_lines(prelim_binary)
    gray_clean = remove_grid_by_inpainting(gray, grid_mask)

    binary = binarize(gray_clean)

    if text_boxes:
        binary = remove_text_regions(binary, text_boxes)

    binary = remove_markers(binary)

    # NOTE: intentionally NO morphological OPEN here —
    # it erases the thin (1-3 px) curve strokes on high-DPI scans.

    if dashed:
        binary = bridge_dashed_lines(binary, kernel_len=9)

    return binary
