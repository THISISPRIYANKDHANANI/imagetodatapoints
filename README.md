# Graph to CSV Extractor

A local Flask + OpenCV tool that extracts accurate X-Y data from engineering
graphs (scanned PDFs or images) so they can be recreated in PI Vision.

## 1. Setup

```bash
cd graph_extractor
python -m venv venv
source venv/bin/activate          # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

`pdf2image` requires **Poppler** to be installed on your system (it is not a
Python package):

- **Windows**: download Poppler binaries and add the `bin` folder to PATH.
- **Mac**: `brew install poppler`
- **Linux**: `sudo apt install poppler-utils`

The first time you run OCR, EasyOCR will download its English text-detection
model (a few hundred MB) - this needs an internet connection once, after
which it works fully offline.

## 2. Run

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

## 3. Workflow

1. **Upload** a PDF or image. PDF pages are converted to high-resolution
   PNGs automatically.
2. **Select a page** from the sidebar thumbnails.
3. **Detect Axes**: click "Detect Axes (OCR)" to auto-read the title and
   tick labels. Correct any misread numbers directly in the tick tables.
   If a tick's pixel position looks off, click into its "Pixel" field then
   click "Pick X-tick pixel" / "Pick Y-tick pixel" and click the exact tick
   mark on the image. Save at least 2 X ticks and 2 Y ticks, then
   **Save Calibration**.
4. **Add Curve**: click the button, name the curve, then click its START
   point and END point on the image. The app traces only that curve,
   ignoring grid lines, axis lines, text, and other curves.
5. **Extraction Settings**: for each traced curve, choose "Step size"
   (e.g. `0.01`) or "Point count" (e.g. `500`) and click **Generate**.
6. **Download**: grab each curve's CSV individually, or click
   **Download All (ZIP)** to get every curve from every page, organized
   into `page_N/` folders.

## 4. CSV format

```
X,Y
120.00,0.5214
120.01,0.5208
```

## 5. How the curve tracing works

1. The page image is denoised and contrast-enhanced.
2. Grid and axis lines are detected (Hough transform, near-horizontal /
   near-vertical only) and removed by **inpainting** the grayscale image -
   this is what lets a curve stay connected as it crosses a grid line,
   instead of being cut into pieces.
3. OCR text boxes are blanked out; small marker glyphs are removed.
4. The remaining ink is skeletonized to a 1-pixel centerline.
5. The connected component under your START click is isolated (this is
   how other curves on the same graph are ignored). If START and END are
   still on different components (e.g. a dashed line), the mask is
   progressively dilated until they join.
6. Dijkstra's shortest path between the two clicks along the skeleton
   gives the pixel-accurate route.
7. Each path point is refined to sub-pixel precision using an
   intensity-weighted centroid perpendicular to the local tangent.

## 6. Known limitations

- Works best on linear (Cartesian) axes; log-scale axes are not
  auto-detected (you can still calibrate manually with tick values, but
  the pixel-to-value mapping used here is linear).
- When several curves run very close together (a few pixels apart) for
  long stretches, they can be merged into a single blob during grid-line
  cleanup. If a traced curve looks wrong in that situation, click START
  and END points in a section where the curves are more clearly separated.
- OCR on scanned/rotated drawings is imperfect - always review the
  detected tick values before saving calibration.
