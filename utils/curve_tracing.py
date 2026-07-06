"""
Traces a single curve between a user-supplied START and END pixel.

Pipeline:
  1. Isolate the connected component the clicks belong to.
  2. Skeletonize to a 1-pixel-wide centerline.
  3. Build a weighted graph where junction pixels (3+ neighbours) get a
     HIGH traversal cost instead of being removed — so Dijkstra stays on
     the curve trunk and avoids grid-line spurs without breaking connectivity.
  4. Dijkstra shortest path.
  5. Sub-pixel centroid refinement perpendicular to the local tangent.
  6. Gaussian smooth to remove residual kinks at grid-line crossings.
"""

import heapq
import math

import cv2
import numpy as np
from skimage.morphology import skeletonize


class CurveTraceError(Exception):
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NB8 = [(-1, -1), (-1, 0), (-1, 1),
        ( 0, -1),           ( 0, 1),
        ( 1, -1), ( 1, 0),  ( 1, 1)]

# Cost penalty applied to junction pixels so Dijkstra avoids them
# unless there is truly no other way through.
_JUNCTION_PENALTY = 50.0

# Extra cost at junctions for edges that deviate from start->end direction.
# This helps keep the trace on the intended curve when lines cross.
_JUNCTION_DIRECTION_PENALTY = 8.0

# Extra cost for nodes that sit away from the user's guide segment.
# Helps keep the trace on the intended line when several lines run close.
_GUIDE_DISTANCE_PENALTY = 2.5

# Snap/search radii tuned for close parallel curves.
_LOCAL_SNAP_RADIUS_MIN = 1
_GLOBAL_SNAP_RADIUS = 8


def _nearest_ink_point(mask: np.ndarray, point: tuple,
                        search_radius: int = _GLOBAL_SNAP_RADIUS) -> tuple:
    """Snaps a user click to the nearest ink pixel within search_radius."""
    x, y = int(round(point[0])), int(round(point[1]))
    h, w = mask.shape
    x0 = max(0, x - search_radius)
    x1 = min(w, x + search_radius + 1)
    y0 = max(0, y - search_radius)
    y1 = min(h, y + search_radius + 1)
    region = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(region)
    if len(xs) == 0:
        raise CurveTraceError(
            "No curve pixels found near the clicked point. "
            "Try clicking directly on the line.")
    dists = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
    idx = np.argmin(dists)
    return (int(xs[idx] + x0), int(ys[idx] + y0))


def _point_to_segment_distance(px: float, py: float,
                               ax: float, ay: float,
                               bx: float, by: float) -> float:
    vx = bx - ax
    vy = by - ay
    denom = vx * vx + vy * vy
    if denom < 1e-12:
        return float(math.hypot(px - ax, py - ay))
    t = ((px - ax) * vx + (py - ay) * vy) / denom
    t = max(0.0, min(1.0, t))
    qx = ax + t * vx
    qy = ay + t * vy
    return float(math.hypot(px - qx, py - qy))


def _segment_corridor_mask(shape: tuple[int, int], start: tuple, end: tuple,
                           corridor_radius: int) -> np.ndarray:
    """Builds a band around the selected segment to keep tracing local."""
    corridor = np.zeros(shape, dtype=np.uint8)
    sx, sy = int(round(start[0])), int(round(start[1]))
    ex, ey = int(round(end[0])), int(round(end[1]))
    cv2.line(corridor, (sx, sy), (ex, ey), 255, 1)

    kernel_size = corridor_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(corridor, kernel, iterations=1)


def _isolate_component(mask: np.ndarray, point: tuple) -> np.ndarray:
    """Returns a mask of only the connected component under point."""
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    x, y = int(round(point[0])), int(round(point[1]))
    label = labels[y, x]
    if label == 0:
        raise CurveTraceError("Clicked point does not lie on a detected curve.")
    return np.where(labels == label, np.uint8(255), np.uint8(0))


def _merge_components_if_needed(mask: np.ndarray,
                                  start: tuple, end: tuple) -> np.ndarray:
    """Progressively dilates until start and end share one component."""
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    sl = labels[int(round(start[1])), int(round(start[0]))]
    el = labels[int(round(end[1])),   int(round(end[0]))]
    if sl == 0 or el == 0:
        raise CurveTraceError(
            "Start or end point does not lie on a detected curve.")
    working = mask
    for _ in range(10):
        if sl == el:
            break
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        working = cv2.dilate(working, k, iterations=1)
        _, labels = cv2.connectedComponents(working, connectivity=8)
        sl = labels[int(round(start[1])), int(round(start[0]))]
        el = labels[int(round(end[1])),   int(round(end[0]))]
    if sl != el:
        raise CurveTraceError(
            "Could not connect start and end points to the same curve.")
    return np.where(labels == sl, np.uint8(255), np.uint8(0))


def _nb_count(coords: set, x: int, y: int) -> int:
    return sum(1 for dx, dy in _NB8 if (x + dx, y + dy) in coords)


def _build_graph(coords: set,
                 preferred_dir: np.ndarray | None = None,
                 guide_segment: tuple[tuple[float, float], tuple[float, float]] | None = None) -> dict:
    """
    Adjacency list with weighted edges.
    Junction pixels (branch points with 3+ neighbours) get a high extra
    cost so Dijkstra strongly prefers passing through non-junction pixels,
    keeping the path on the curve trunk rather than detouring along
    grid-line spurs — WITHOUT removing them and breaking connectivity.
    """
    graph = {}
    degree = {(x, y): _nb_count(coords, x, y) for (x, y) in coords}
    guide_dist = {}
    if guide_segment is not None:
        (ax, ay), (bx, by) = guide_segment
        guide_dist = {
            (x, y): _point_to_segment_distance(float(x), float(y), ax, ay, bx, by)
            for (x, y) in coords
        }
    for (x, y) in coords:
        nb_cnt = degree[(x, y)]
        # Base node penalty: junction pixels are expensive to visit
        node_penalty = _JUNCTION_PENALTY if nb_cnt >= 3 else 0.0
        if guide_segment is not None:
            node_penalty += _GUIDE_DISTANCE_PENALTY * guide_dist[(x, y)]
        edges = []
        for dx, dy in _NB8:
            nb = (x + dx, y + dy)
            if nb in coords:
                edge_cost = math.hypot(dx, dy) + node_penalty
                # At branch points, prefer outgoing edges aligned with
                # start->end direction to avoid jumping to crossing lines.
                if preferred_dir is not None and (nb_cnt >= 3 or degree[nb] >= 3):
                    step = np.array([dx, dy], dtype=np.float64)
                    step /= (np.hypot(step[0], step[1]) + 1e-12)
                    cos_sim = float(np.dot(step, preferred_dir))
                    edge_cost += _JUNCTION_DIRECTION_PENALTY * (1.0 - cos_sim)
                edges.append((nb, edge_cost))
        graph[(x, y)] = edges
    return graph


def _nearest_node(coords: set, point: tuple) -> tuple:
    px, py = point
    arr = np.array(list(coords), dtype=np.float64)
    d = (arr[:, 0] - px) ** 2 + (arr[:, 1] - py) ** 2
    i = np.argmin(d)
    return (int(arr[i, 0]), int(arr[i, 1]))


def _dijkstra(graph: dict, start: tuple, end: tuple) -> list:
    dist  = {start: 0.0}
    prev  = {}
    visited = set()
    pq = [(0.0, start)]

    while pq:
        d, node = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        if node == end:
            break
        for nb, cost in graph.get(node, []):
            nd = d + cost
            if nb not in dist or nd < dist[nb]:
                dist[nb] = nd
                prev[nb] = node
                heapq.heappush(pq, (nd, nb))

    if end not in prev and start != end:
        raise CurveTraceError(
            "No connected path found between the start and end points. "
            "Try clicking closer to the line ends.")

    path = [end]
    node = end
    while node != start:
        node = prev[node]
        path.append(node)
    path.reverse()
    return path


def _subpixel_refine(path: list, gray: np.ndarray, window: int = 3) -> list:
    """
    Moves each path pixel to the intensity-weighted centroid taken
    perpendicular to the local tangent (dark ink = high weight).
    Small window (3) avoids being pulled onto nearby grid lines.
    """
    h, w = gray.shape
    inv = 255.0 - gray.astype(np.float64)
    refined = []
    n = len(path)

    for i, (x, y) in enumerate(path):
        i0 = max(0, i - 3)
        i1 = min(n - 1, i + 3)
        tx = path[i1][0] - path[i0][0]
        ty = path[i1][1] - path[i0][1]
        norm = math.hypot(tx, ty)
        if norm < 1e-6:
            refined.append((float(x), float(y)))
            continue

        px_, py_ = -ty / norm, tx / norm       # perpendicular unit vector
        weights, positions = [], []
        for t in range(-window, window + 1):
            sx = x + px_ * t
            sy = y + py_ * t
            ix, iy = int(round(sx)), int(round(sy))
            if 0 <= ix < w and 0 <= iy < h:
                wt = inv[iy, ix]
                if wt > 0:
                    weights.append(wt)
                    positions.append((sx, sy))

        if not weights or sum(weights) < 1e-6:
            refined.append((float(x), float(y)))
            continue

        total = sum(weights)
        rx = sum(p[0] * ww for p, ww in zip(positions, weights)) / total
        ry = sum(p[1] * ww for p, ww in zip(positions, weights)) / total
        refined.append((rx, ry))

    return refined


def _smooth_path(pts: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Gaussian-weighted moving average along the path.
    Removes residual 1-2 px kinks at grid-line crossings while keeping
    the overall curve shape intact.
    """
    n = len(pts)
    if n < 5:
        return pts

    hw = max(2, int(math.ceil(3 * sigma)))
    kx = np.arange(-hw, hw + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()

    smoothed = np.empty_like(pts)
    for col in range(2):
        conv = np.convolve(pts[:, col], kernel, mode='same')
        # np.convolve(..., mode='same') returns length max(N, M). When the
        # kernel is longer than the signal, this can exceed N and cause a
        # broadcast error on assignment. Center-crop to N in that case.
        if conv.shape[0] != n:
            extra = conv.shape[0] - n
            start = max(0, extra // 2)
            conv = conv[start:start + n]
            if conv.shape[0] < n:
                conv = np.pad(conv, (0, n - conv.shape[0]), mode='edge')
        smoothed[:, col] = conv

    # Preserve original endpoints (convolution boundary artefacts)
    edge = min(hw, n // 4)
    smoothed[:edge]  = pts[:edge]
    smoothed[-edge:] = pts[-edge:]

    return smoothed


def _straighten_near_linear_path(pts: np.ndarray,
                                 max_deviation_px: float = 6.0,
                                 max_deviation_ratio: float = 0.05,
                                 max_length_ratio: float = 1.03) -> np.ndarray:
    """
    If the traced path is already close to a straight segment, project it
    back onto the start-end line so small kinks at grid crossings disappear.
    """
    if len(pts) < 2:
        return pts

    start = pts[0]
    end = pts[-1]
    line_vec = end - start
    line_len = float(np.hypot(line_vec[0], line_vec[1]))
    if line_len < 1e-6:
        return pts

    unit = line_vec / line_len
    offsets = pts - start
    proj = offsets @ unit
    perp = offsets - np.outer(proj, unit)
    deviations = np.hypot(perp[:, 0], perp[:, 1])

    segment_lengths = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    path_len = float(segment_lengths.sum())
    if path_len / line_len > max_length_ratio:
        return pts

    if deviations.max(initial=0.0) > max(max_deviation_px, max_deviation_ratio * line_len):
        return pts
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total < 1e-6:
        return pts

    fractions = cumulative / total
    straight_pts = start + np.outer(fractions * line_len, unit)
    return straight_pts


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def trace_curve(ink_mask: np.ndarray, gray: np.ndarray,
                start: tuple, end: tuple) -> np.ndarray:
    """
    Returns an (N, 2) float64 array of smoothed sub-pixel (x, y)
    coordinates tracing the curve from start to end.
    """
    # Keep raw click locations: they are the user's intent anchor.
    raw_start = (float(start[0]), float(start[1]))
    raw_end = (float(end[0]), float(end[1]))

    pref_vec = np.array([end[0] - start[0], end[1] - start[1]], dtype=np.float64)
    pref_norm = float(np.hypot(pref_vec[0], pref_vec[1]))
    preferred_dir = (pref_vec / pref_norm) if pref_norm > 1e-6 else None

    last_error = None
    for corridor_radius in (3, 5, 7, 10, 14, 18):
        try:
            # Restrict tracing to a corridor between the selected points so nearby
            # curves do not get merged into the same search region.
            corridor = _segment_corridor_mask(ink_mask.shape, raw_start, raw_end, corridor_radius)
            local_mask = np.where((ink_mask > 0) & (corridor > 0), np.uint8(255), np.uint8(0))

            # 1. Snap clicks to nearby ink inside the current local corridor first.
            # Fallback to global mask only if needed.
            local_snap_radius = max(_LOCAL_SNAP_RADIUS_MIN, corridor_radius // 4)
            try:
                start = _nearest_ink_point(local_mask, raw_start, search_radius=local_snap_radius)
                end = _nearest_ink_point(local_mask, raw_end, search_radius=local_snap_radius)
            except CurveTraceError:
                start = _nearest_ink_point(ink_mask, raw_start, search_radius=_GLOBAL_SNAP_RADIUS)
                end = _nearest_ink_point(ink_mask, raw_end, search_radius=_GLOBAL_SNAP_RADIUS)

            # 2. Isolate the component
            component = _isolate_component(local_mask, start)
            if component[int(round(end[1])), int(round(end[0]))] == 0:
                component = _merge_components_if_needed(local_mask, start, end)

            # 3. Skeletonize
            skeleton = skeletonize(component > 0).astype(np.uint8)
            if skeleton.sum() == 0:
                raise CurveTraceError("Skeletonization produced an empty curve.")

            # 4. Build weighted graph (junctions get high cost + directional bias)
            coords = set(zip(*np.nonzero(skeleton)[::-1]))   # (x, y) pairs
            pref_vec = np.array([end[0] - start[0], end[1] - start[1]], dtype=np.float64)
            pref_norm = float(np.hypot(pref_vec[0], pref_vec[1]))
            preferred_dir = (pref_vec / pref_norm) if pref_norm > 1e-6 else None
            graph = _build_graph(coords, preferred_dir, guide_segment=(raw_start, raw_end))

            # 5. Dijkstra
            start_node = _nearest_node(coords, start)
            end_node   = _nearest_node(coords, end)
            pixel_path = _dijkstra(graph, start_node, end_node)
            break
        except CurveTraceError as e:
            last_error = e
            pixel_path = None
    else:
        if last_error is not None:
            raise last_error
        raise CurveTraceError("Could not trace the selected curve.")

    # 6. Sub-pixel refinement
    refined = _subpixel_refine(pixel_path, gray)
    pts = np.array(refined, dtype=np.float64)

    # 7. Gaussian smooth to remove intersection kinks
    pts = _smooth_path(pts, sigma=2.0)

    # 8. If the traced path is already almost a straight line, snap it back
    # to the line segment so grid crossings do not leave visible wiggles.
    pts = _straighten_near_linear_path(pts)

    return pts
