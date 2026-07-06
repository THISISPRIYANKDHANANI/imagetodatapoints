"""
Turns a traced curve's raw (x_data, y_data) points into an evenly
spaced output series (either at a fixed X step, or at a fixed count of
evenly spaced points), and writes CSV / ZIP files for download.
"""

import csv
import io
import os
import zipfile

import numpy as np
from scipy.interpolate import interp1d


def _decimals_for_step(step: float) -> int:
    """Chooses X-column decimal places that comfortably represent the step size."""
    text = f"{step:.10f}".rstrip("0")
    if "." not in text:
        return 2
    decimals = len(text.split(".")[1])
    return max(2, min(decimals, 6))


def resample_by_step(data_points: np.ndarray, step: float) -> np.ndarray:
    """data_points: (N,2) sorted by X. Returns evenly-stepped (M,2) array."""
    order = np.argsort(data_points[:, 0])
    pts = data_points[order]
    x, y = pts[:, 0], pts[:, 1]
    x, unique_idx = np.unique(x, return_index=True)
    y = y[unique_idx]
    if len(x) < 2:
        raise ValueError("Not enough distinct points along X to resample.")

    f = interp1d(x, y, kind="linear", assume_sorted=True)
    x_min, x_max = x[0], x[-1]

    n_steps = int(np.floor((x_max - x_min) / step + 1e-9)) + 1
    xs_new = x_min + step * np.arange(n_steps)
    xs_new = xs_new[xs_new <= x_max + 1e-9]
    if xs_new[-1] < x_max - 1e-9:
        xs_new = np.append(xs_new, x_max)

    ys_new = f(xs_new)
    return np.stack([xs_new, ys_new], axis=1)


def resample_by_count(data_points: np.ndarray, num_points: int) -> np.ndarray:
    """Evenly spaced in X across the curve's full range, count = num_points."""
    order = np.argsort(data_points[:, 0])
    pts = data_points[order]
    x, y = pts[:, 0], pts[:, 1]
    x, unique_idx = np.unique(x, return_index=True)
    y = y[unique_idx]
    if len(x) < 2:
        raise ValueError("Not enough distinct points along X to resample.")

    f = interp1d(x, y, kind="linear", assume_sorted=True)
    xs_new = np.linspace(x[0], x[-1], num_points)
    ys_new = f(xs_new)
    return np.stack([xs_new, ys_new], axis=1)


def write_csv(points: np.ndarray, path: str, step: float = None):
    x_decimals = _decimals_for_step(step) if step else 4
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["X", "Y"])
        for x, y in points:
            writer.writerow([f"{x:.{x_decimals}f}", f"{y:.4f}"])


def csv_bytes(points: np.ndarray, step: float = None) -> bytes:
    x_decimals = _decimals_for_step(step) if step else 4
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["X", "Y"])
    for x, y in points:
        writer.writerow([f"{x:.{x_decimals}f}", f"{y:.4f}"])
    return buf.getvalue().encode("utf-8")


def build_zip(curve_entries: list, zip_path: str):
    """
    curve_entries: list of dicts {"page": int, "filename": str, "points": (N,2) array, "step": float or None}
    Organizes CSVs into folders by page inside the zip.
    """
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for entry in curve_entries:
            arcname = os.path.join(f"page_{entry['page']}", entry["filename"])
            zf.writestr(arcname, csv_bytes(entry["points"], entry.get("step")))
