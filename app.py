"""
Graph to CSV Extractor - Flask backend.

All heavy lifting (CV preprocessing, curve tracing, OCR, calibration,
resampling, export) lives in utils/. This file only wires HTTP routes
to those functions and keeps per-session state in memory.
"""

import os
import re
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from utils import calibration, curve_tracing, export_utils, ocr_utils, pdf_utils, preprocessing

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
TEMP_DIR = os.path.join(BASE_DIR, "temp")

# Create folders if they don't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB

# In-memory session store. Fine for a single-user local tool.
SESSIONS = {}


def _session_dir(session_id):
    return os.path.join(TEMP_DIR, session_id)


def _get_session(session_id):
    session = SESSIONS.get(session_id)
    if session is None:
        raise KeyError(f"Unknown session_id: {session_id}")
    return session


def _get_page_image_bgr(session, page):
    cache = session.setdefault("_image_cache", {})
    if page not in cache:
        page_info = next(p for p in session["pages"] if p["page"] == page)
        cache[page] = cv2.imread(page_info["path"])
    return cache[page]


def _get_ink_mask(session, page, text_boxes=None):
    cache = session.setdefault("_mask_cache", {})
    if page not in cache:
        image_bgr = _get_page_image_bgr(session, page)
        boxes = text_boxes if text_boxes is not None else session.get("_text_boxes", {}).get(page, [])
        cache[page] = preprocessing.build_ink_mask(image_bgr, boxes)
    return cache[page]


def _get_gray(session, page):
    cache = session.setdefault("_gray_cache", {})
    if page not in cache:
        image_bgr = _get_page_image_bgr(session, page)
        gray = preprocessing.to_gray(image_bgr)
        gray = preprocessing.denoise(gray)
        gray = preprocessing.enhance_contrast(gray)
        cache[page] = gray
    return cache[page]


def _safe_filename_base(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "Curve"


def _unique_curve_filename(base_name, seen):
    base = _safe_filename_base(base_name)
    count = seen.get(base, 0) + 1
    seen[base] = count
    return f"{base}.csv" if count == 1 else f"{base}_{count}.csv"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400
    file = request.files["file"]
    filename = file.filename
    if not filename:
        return jsonify({"error": "Empty filename."}), 400

    ext_ok = pdf_utils.is_pdf(filename) or pdf_utils.is_supported_image(filename)
    if not ext_ok:
        return jsonify({"error": "Unsupported file type."}), 400

    session_id = uuid.uuid4().hex
    session_dir = _session_dir(session_id)
    os.makedirs(session_dir, exist_ok=True)

    upload_path = os.path.join(session_dir, filename)
    file.save(upload_path)

    pages = pdf_utils.load_pages(upload_path, os.path.join(session_dir, "pages"))

    SESSIONS[session_id] = {
        "id": session_id,
        "dir": session_dir,
        "source_filename": filename,
        "pages": pages,
        "calibration": {},
        "curves": {},
    }

    return jsonify({
        "session_id": session_id,
        "pages": [
            {"page": p["page"], "width": p["width"], "height": p["height"],
             "url": f"/api/page_image/{session_id}/{p['page']}"}
            for p in pages
        ],
    })


@app.route("/api/debug_mask/<session_id>/<int:page>")
def debug_mask(session_id, page):
    """Returns the ink mask as a PNG so you can visually verify the preprocessing."""
    session = _get_session(session_id)
    ink_mask = _get_ink_mask(session, page)
    mask_path = os.path.join(session["dir"], f"debug_mask_page{page}.png")
    import cv2 as _cv2
    _cv2.imwrite(mask_path, ink_mask)
    directory, fname = os.path.split(mask_path)
    return send_from_directory(directory, fname)


@app.route("/api/page_image/<session_id>/<int:page>")
def page_image(session_id, page):
    session = _get_session(session_id)
    page_info = next(p for p in session["pages"] if p["page"] == page)
    directory, fname = os.path.split(page_info["path"])
    return send_from_directory(directory, fname)


@app.route("/api/ocr", methods=["POST"])
def run_ocr():
    payload = request.get_json(force=True)
    session_id = payload["session_id"]
    page = int(payload["page"])

    session = _get_session(session_id)
    image_bgr = _get_page_image_bgr(session, page)

    detections = ocr_utils.detect_text(image_bgr)
    text_boxes = ocr_utils.all_text_boxes(detections)
    session.setdefault("_text_boxes", {})[page] = text_boxes

    # rebuild ink mask now that text boxes are known, in case it was
    # already cached without them
    session.setdefault("_mask_cache", {})[page] = preprocessing.build_ink_mask(image_bgr, text_boxes)

    plot_bbox = ocr_utils.estimate_plot_bbox(image_bgr.shape, session["_mask_cache"][page])
    classified = ocr_utils.classify_axis_labels(detections, plot_bbox)

    return jsonify({
        "title": classified["title"],
        "x_ticks": classified["x_ticks"],
        "y_ticks": classified["y_ticks"],
        "plot_bbox": plot_bbox,
    })


@app.route("/api/calibrate", methods=["POST"])
def calibrate():
    payload = request.get_json(force=True)
    session_id = payload["session_id"]
    page = int(payload["page"])
    x_ticks = payload["x_ticks"]   # [{"pixel": float, "value": float}, ...]
    y_ticks = payload["y_ticks"]

    session = _get_session(session_id)

    try:
        calib = calibration.AxisCalibration(
            x_pixels=[t["pixel"] for t in x_ticks],
            x_values=[t["value"] for t in x_ticks],
            y_pixels=[t["pixel"] for t in y_ticks],
            y_values=[t["value"] for t in y_ticks],
        )
    except calibration.CalibrationError as e:
        return jsonify({"error": str(e)}), 400

    session["calibration"][page] = calib
    return jsonify({"ok": True, "calibration": calib.to_dict()})


@app.route("/api/trace_curve", methods=["POST"])
def trace_curve_route():
    payload = request.get_json(force=True)
    session_id = payload["session_id"]
    page = int(payload["page"])
    name = payload.get("name") or f"Curve_{len(_get_session(session_id)['curves']) + 1}"
    points_payload = payload.get("points")
    if points_payload:
        points = [tuple(p) for p in points_payload]
        if len(points) < 2:
            return jsonify({"error": "At least 2 points are required for tracing."}), 400
    else:
        start = tuple(payload["start"])
        end = tuple(payload["end"])
        points = [start, end]

    session = _get_session(session_id)
    # Always rebuild the ink mask fresh for each trace request
    # so stale cached masks from a previous (possibly bad) preprocessing run
    # don't cause repeated failures.
    session.get("_mask_cache", {}).pop(page, None)
    session.get("_gray_cache", {}).pop(page, None)
    session.get("_image_cache", {}).pop(page, None)
    ink_mask = _get_ink_mask(session, page)
    gray = _get_gray(session, page)

    try:
        segment_paths = []
        for i in range(len(points) - 1):
            seg_start = points[i]
            seg_end = points[i + 1]
            seg_path = curve_tracing.trace_curve(ink_mask, gray, seg_start, seg_end)
            if i > 0 and len(seg_path) > 0:
                seg_path = seg_path[1:]
            segment_paths.append(seg_path)

        if not segment_paths:
            return jsonify({"error": "No trace segments were produced."}), 400

        pixel_path = np.vstack(segment_paths)
    except curve_tracing.CurveTraceError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Tracing failed: {str(e)}"}), 500

    curve_id = uuid.uuid4().hex
    curve = {
        "id": curve_id,
        "page": page,
        "name": name,
        "pixel_path": pixel_path.tolist(),
    }

    # Apply calibration if available for this page
    calib = session["calibration"].get(page)
    data_path = None
    if calib is not None:
        data_path = calib.pixel_to_data(pixel_path)
        curve["data_path"] = data_path.tolist()

    # Auto-generate resampled points (500 evenly-spaced points along X)
    # using data_path if calibrated, otherwise raw pixel coordinates
    points_for_export = data_path if data_path is not None else pixel_path
    try:
        resampled = export_utils.resample_by_count(points_for_export, 500)
    except ValueError:
        resampled = points_for_export  # fallback: use raw points as-is

    session["curves"][curve_id] = {
        "page": page,
        "name": name,
        "pixel_path": pixel_path,
        "data_path": data_path,
        "resampled": resampled,
        "step": None,
        "calibrated": calib is not None,
    }

    curve["ready"] = True
    curve["point_count"] = len(resampled)

    return jsonify(curve)


@app.route("/api/resample", methods=["POST"])
def resample_route():
    payload = request.get_json(force=True)
    session_id = payload["session_id"]
    curve_id = payload["curve_id"]
    mode = payload["mode"]   # "step" or "count"
    value = payload["value"]

    session = _get_session(session_id)
    curve = session["curves"].get(curve_id)
    if curve is None:
        return jsonify({"error": "Unknown curve_id."}), 404

    # Use calibrated data if available, otherwise fall back to pixel path
    points = curve["data_path"] if curve["data_path"] is not None else curve["pixel_path"]

    try:
        if mode == "step":
            step = float(value)
            resampled = export_utils.resample_by_step(points, step)
            curve["step"] = step
        elif mode == "count":
            count = int(value)
            if count < 2:
                return jsonify({"error": "Point count must be at least 2."}), 400
            resampled = export_utils.resample_by_count(points, count)
            curve["step"] = None
        else:
            return jsonify({"error": "mode must be 'step' or 'count'."}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    curve["resampled"] = resampled

    return jsonify({
        "curve_id": curve_id,
        "points": resampled.tolist(),
    })


@app.route("/api/export/<session_id>/<curve_id>")
def export_single(session_id, curve_id):
    session = _get_session(session_id)
    curve = session["curves"].get(curve_id)
    if curve is None:
        return jsonify({"error": "Unknown curve_id."}), 404
    if curve["resampled"] is None:
        return jsonify({"error": "Curve not ready for export."}), 400

    filename = f"{_safe_filename_base(curve['name'])}.csv"
    out_path = os.path.join(OUTPUT_DIR, f"{session_id}_{curve_id}.csv")
    export_utils.write_csv(curve["resampled"], out_path, step=curve.get("step"))

    return send_file(out_path, as_attachment=True, download_name=filename)


@app.route("/api/export_all/<session_id>")
def export_all(session_id):
    session = _get_session(session_id)
    entries = []
    seen_names = {}
    for curve in session["curves"].values():
        if curve["resampled"] is None:
            continue
        entries.append({
            "page": curve["page"],
            "filename": _unique_curve_filename(curve["name"], seen_names),
            "points": curve["resampled"],
            "step": curve.get("step"),
        })

    if not entries:
        return jsonify({"error": "No resampled curves are ready for export yet."}), 400

    zip_path = os.path.join(OUTPUT_DIR, f"{session_id}_all_curves.zip")
    export_utils.build_zip(entries, zip_path)

    source_name = os.path.splitext(session["source_filename"])[0]
    return send_file(zip_path, as_attachment=True, download_name=f"{source_name}_curves.zip")


if __name__ == "__main__":
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
