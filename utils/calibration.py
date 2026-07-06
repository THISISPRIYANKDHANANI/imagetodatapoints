"""
Fits a pixel -> real-world-value mapping for each axis from a set of
(pixel, value) tick points, then applies that mapping to traced curve
coordinates.

Engineering correction curves like these are drawn on linear axes, so
a simple least-squares line (value = a * pixel + b) is used. With
exactly two points this reduces to an exact two-point calibration;
with more points (extra OCR ticks) it becomes a robust best fit that
averages out small OCR/click errors.
"""

import numpy as np


class CalibrationError(Exception):
    pass


def fit_axis(pixel_positions: list, values: list) -> tuple:
    if len(pixel_positions) < 2:
        raise CalibrationError("At least two tick points are required to calibrate an axis.")
    pixels = np.asarray(pixel_positions, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    a, b = np.polyfit(pixels, vals, 1)
    return float(a), float(b)


class AxisCalibration:
    def __init__(self, x_pixels, x_values, y_pixels, y_values):
        self.ax, self.bx = fit_axis(x_pixels, x_values)
        self.ay, self.by = fit_axis(y_pixels, y_values)

    def pixel_to_data(self, points_px: np.ndarray) -> np.ndarray:
        """points_px: (N,2) array of (x_pixel, y_pixel) -> (N,2) array of (x_data, y_data)."""
        x_data = self.ax * points_px[:, 0] + self.bx
        y_data = self.ay * points_px[:, 1] + self.by
        return np.stack([x_data, y_data], axis=1)

    def to_dict(self):
        return {"ax": self.ax, "bx": self.bx, "ay": self.ay, "by": self.by}

    @classmethod
    def from_dict(cls, d):
        obj = cls.__new__(cls)
        obj.ax, obj.bx = d["ax"], d["bx"]
        obj.ay, obj.by = d["ay"], d["by"]
        return obj
