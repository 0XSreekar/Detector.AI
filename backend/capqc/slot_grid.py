"""Pure-geometry 10 x 5 slot grid fitting and detection assignment."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

Detection = Tuple[str, float, float, float, float]
Slot = Tuple[int, int]  # (row, col), 0-indexed


@dataclass(frozen=True)
class GridFit:
    """Fitted perspective transform between grid coordinates (col, row) and pixels (x, y)."""

    ok: bool
    rows: int
    cols: int
    homography: Optional[np.ndarray] = None  # 3x3 float64: (col, row) -> (x, y)
    inv_homography: Optional[np.ndarray] = None  # 3x3 float64: (x, y) -> (col, row)
    centers: Optional[np.ndarray] = None  # (rows, cols, 2) float64 image coords
    spacing_row: float = 0.0
    spacing_col: float = 0.0
    ambiguous: bool = False
    reason: str = ""


@dataclass(frozen=True)
class GridAssignment:
    """Mapping from lid / empty_slot detections onto a fitted rows x cols slot grid."""

    ok: bool
    filled: Tuple[Slot, ...]
    empty: Tuple[Slot, ...]
    hidden: Tuple[Slot, ...]
    extra_lids: Tuple[int, ...]
    extra_holes: Tuple[int, ...]
    lid_to_slot: Dict[int, Slot]
    hole_to_slot: Dict[int, Slot]
    ambiguous: bool = False
    reason: str = ""


def _all_slots(rows: int, cols: int) -> Tuple[Slot, ...]:
    return tuple((r, c) for r in range(rows) for c in range(cols))


def _project_points(matrix: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a 3x3 homography to (N, 2) points; returns (projected_xy, homogeneous_w)."""
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.hstack([pts.astype(np.float64), ones])
    out = hom @ matrix.T
    w = out[:, 2]
    safe_w = np.where(np.abs(w) > 1e-12, w, 1.0)
    xy = out[:, :2] / safe_w[:, None]
    return xy, w


def _build_centers(homography: np.ndarray, rows: int, cols: int) -> np.ndarray:
    grid_pts = np.array(
        [[float(c), float(r)] for r in range(rows) for c in range(cols)],
        dtype=np.float64,
    )
    xy, _ = _project_points(homography, grid_pts)
    return xy.reshape((rows, cols, 2))


def _estimate_base_spacing(dist_matrix: np.ndarray) -> float:
    """Robustly estimate local lattice pitch from median nearest-neighbor distance."""
    nn = np.min(dist_matrix, axis=1)
    return float(np.median(nn))


def _estimate_axes(
    pts: np.ndarray,
    dist_matrix: np.ndarray,
    d0: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate orthonormal lattice axes (u1, u2) modulo 90 degrees."""
    n = pts.shape[0]
    diffs = pts[None, :, :] - pts[:, None, :]  # (n, n, 2): pts[j] - pts[i]
    mask = (dist_matrix >= 0.55 * d0) & (dist_matrix <= 1.25 * d0)
    vecs = diffs[mask]
    lens = dist_matrix[mask]

    angle: Optional[float] = None
    if vecs.shape[0] >= 4:
        thetas = np.arctan2(vecs[:, 1], vecs[:, 0])
        sigma = 0.25 * d0
        weights = np.exp(-((lens - d0) / sigma) ** 2)
        c4 = float(np.sum(weights * np.cos(4.0 * thetas)))
        s4 = float(np.sum(weights * np.sin(4.0 * thetas)))
        w_sum = float(np.sum(weights))
        if w_sum > 1e-9 and math.hypot(c4, s4) / w_sum >= 0.25:
            angle = 0.25 * math.atan2(s4, c4)

    if angle is None:
        # Fallback: PCA of points with a reasonable nearest neighbor.
        nn = np.min(dist_matrix, axis=1)
        keep = nn <= 2.5 * d0
        sample = pts[keep] if np.count_nonzero(keep) >= 3 else pts
        centered = sample - np.median(sample, axis=0)
        cov = np.cov(centered.T)
        if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            angle = math.atan2(float(major[1]), float(major[0]))
        else:
            angle = 0.0

    # Normalise base angle into [0, pi/2).
    while angle < 0.0:
        angle += math.pi * 0.5
    while angle >= math.pi * 0.5:
        angle -= math.pi * 0.5

    u1 = np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)
    u2 = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float64)
    _ = n
    return u1, u2


def _estimate_axis_pitches(
    pts: np.ndarray,
    dist_matrix: np.ndarray,
    d0: float,
    u1: np.ndarray,
    u2: np.ndarray,
) -> Tuple[float, float]:
    """Estimate separate lattice pitches (d1, d2) along u1 and u2."""
    diffs = pts[None, :, :] - pts[:, None, :]
    in_range = (dist_matrix > 0.35 * d0) & (dist_matrix <= 1.85 * d0)
    d1_samples: List[float] = []
    d2_samples: List[float] = []

    n = pts.shape[0]
    for i in range(n):
        js = np.flatnonzero(in_range[i])
        if js.size == 0:
            continue
        vs = diffs[i, js]
        p1 = np.abs(vs @ u1)
        p2 = np.abs(vs @ u2)
        ds = dist_matrix[i, js]

        m1 = (p1 > 0.55 * ds) & (p2 < 0.45 * p1)
        if np.any(m1):
            d1_samples.append(float(np.min(p1[m1])))
        m2 = (p2 > 0.55 * ds) & (p1 < 0.45 * p2)
        if np.any(m2):
            d2_samples.append(float(np.min(p2[m2])))

    d1 = float(np.median(d1_samples)) if len(d1_samples) >= 3 else d0
    d2 = float(np.median(d2_samples)) if len(d2_samples) >= 3 else d0
    if d1 <= 1e-6:
        d1 = d0
    if d2 <= 1e-6:
        d2 = d0
    return d1, d2


def _build_lattice_components(
    pts: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    d1: float,
    d2: float,
) -> List[Dict[int, Tuple[int, int]]]:
    """Link mutual cardinal neighbors and BFS-assign integer coordinates per component."""
    n = pts.shape[0]
    directions = (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
    )

    # best[i][dir_idx] = (score, j)
    best: List[Dict[int, Tuple[float, int]]] = [{} for _ in range(n)]
    diffs = pts[None, :, :] - pts[:, None, :]
    t1_mat = (diffs @ u1) / d1
    t2_mat = (diffs @ u2) / d2

    for i in range(n):
        t1 = t1_mat[i]
        t2 = t2_mat[i]
        for d_idx, (s1, s2) in enumerate(directions):
            if s1 != 0:
                par = t1 * s1
                perp = np.abs(t2)
            else:
                par = t2 * s2
                perp = np.abs(t1)
            valid = (par >= 0.50) & (par <= 1.50) & (perp <= 0.46)
            valid[i] = False
            js = np.flatnonzero(valid)
            if js.size == 0:
                continue
            scores = (par[js] - 1.0) ** 2 + perp[js] ** 2
            pick = int(np.argmin(scores))
            best[i][d_idx] = (float(scores[pick]), int(js[pick]))

    # Keep mutual best cardinal edges.
    opposite = {0: 1, 1: 0, 2: 3, 3: 2}
    adj: List[List[Tuple[int, int, int]]] = [[] for _ in range(n)]
    for i in range(n):
        for d_idx, (_, j) in best[i].items():
            opp = opposite[d_idx]
            if opp in best[j] and best[j][opp][1] == i:
                s1, s2 = directions[d_idx]
                adj[i].append((j, s1, s2))

    visited: Set[int] = set()
    components: List[Dict[int, Tuple[int, int]]] = []
    for start in range(n):
        if start in visited:
            continue
        coords: Dict[int, Tuple[int, int]] = {start: (0, 0)}
        queue: deque[int] = deque([start])
        visited.add(start)
        while queue:
            u = queue.popleft()
            cu1, cu2 = coords[u]
            for v, s1, s2 in adj[u]:
                cand = (cu1 + s1, cu2 + s2)
                if v not in visited:
                    visited.add(v)
                    coords[v] = cand
                    queue.append(v)
        components.append(coords)

    components.sort(key=len, reverse=True)
    return components


def _merge_components(
    pts: np.ndarray,
    components: List[Dict[int, Tuple[int, int]]],
    u1: np.ndarray,
    u2: np.ndarray,
    d1: float,
    d2: float,
    min_merge_size: int = 3,
) -> Dict[int, Tuple[int, int]]:
    """Merge large disconnected box components (e.g. a whole hidden middle row)."""
    merged = dict(components[0])
    if len(components) == 1:
        return merged

    for comp in components[1:]:
        if len(comp) < min_merge_size:
            continue
        a_idx = np.array(list(merged.keys()), dtype=np.intp)
        b_idx = np.array(list(comp.keys()), dtype=np.intp)
        a_g = np.array([merged[i] for i in a_idx], dtype=np.float64)
        b_g = np.array([comp[i] for i in b_idx], dtype=np.float64)

        delta_xy = np.mean(pts[b_idx], axis=0) - np.mean(pts[a_idx], axis=0)
        frac_1 = float(np.dot(delta_xy, u1)) / d1 - float(np.mean(b_g[:, 0]) - np.mean(a_g[:, 0]))
        frac_2 = float(np.dot(delta_xy, u2)) / d2 - float(np.mean(b_g[:, 1]) - np.mean(a_g[:, 1]))
        off_1 = int(round(frac_1))
        off_2 = int(round(frac_2))
        if abs(frac_1 - off_1) > 0.45 or abs(frac_2 - off_2) > 0.45:
            continue

        occupied = set(merged.values())
        shifted = {i: (g1 + off_1, g2 + off_2) for i, (g1, g2) in comp.items()}
        if any(coord in occupied for coord in shifted.values()):
            continue
        merged.update(shifted)

    return merged


def _best_windows(
    occupied: Set[Tuple[int, int]],
    span1: int,
    span2: int,
) -> Tuple[int, List[Tuple[int, int]]]:
    """Find all (o1, o2) origins for a (span1, span2) window maximizing occupied cells."""
    g1_vals = [c[0] for c in occupied]
    g2_vals = [c[1] for c in occupied]
    min1, max1 = min(g1_vals), max(g1_vals)
    min2, max2 = min(g2_vals), max(g2_vals)

    # Candidate origins must overlap at least the minimum/maximum extents without gratuitous empty borders.
    o1_lo = min(min1, max1 - span1 + 1)
    o1_hi = max(min1, max1 - span1 + 1)
    o2_lo = min(min2, max2 - span2 + 1)
    o2_hi = max(min2, max2 - span2 + 1)

    best_count = -1
    best_origins: List[Tuple[int, int]] = []
    for o1 in range(o1_lo, o1_hi + 1):
        for o2 in range(o2_lo, o2_hi + 1):
            count = sum(
                1
                for g1, g2 in occupied
                if o1 <= g1 < o1 + span1 and o2 <= g2 < o2 + span2
            )
            if count > best_count:
                best_count = count
                best_origins = [(o1, o2)]
            elif count == best_count:
                best_origins.append((o1, o2))
    return best_count, best_origins


def _fit_homography_from_pairs(
    grid_rc: np.ndarray,
    img_xy: np.ndarray,
    reproj_threshold: float,
) -> Optional[np.ndarray]:
    """Fit homography mapping (col, row) -> (x, y) using RANSAC then least-squares refit."""
    if grid_rc.shape[0] < 4:
        return None
    src = np.column_stack([grid_rc[:, 1], grid_rc[:, 0]]).astype(np.float64)  # (col, row)
    dst = img_xy.astype(np.float64)

    # Check collinearity on src and dst.
    if np.unique(src[:, 0]).size < 2 or np.unique(src[:, 1]).size < 2:
        return None

    h_mat, inlier_mask = cv2.findHomography(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=max(1.0, float(reproj_threshold)),
    )
    if h_mat is None or not np.all(np.isfinite(h_mat)):
        return None

    if inlier_mask is not None:
        inliers = inlier_mask.ravel().astype(bool)
        if (
            np.count_nonzero(inliers) >= 4
            and np.unique(src[inliers, 0]).size >= 2
            and np.unique(src[inliers, 1]).size >= 2
        ):
            h_refit, _ = cv2.findHomography(src[inliers], dst[inliers], method=0)
            if h_refit is not None and np.all(np.isfinite(h_refit)):
                h_mat = h_refit

    # Normalize so H[2, 2] == 1 when possible.
    if abs(h_mat[2, 2]) > 1e-12:
        h_mat = h_mat / h_mat[2, 2]

    det = float(np.linalg.det(h_mat))
    if abs(det) < 1e-12 or not math.isfinite(det):
        return None
    return h_mat


def _canonicalize_homography(h_mat: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Orient (row, col) canonically so row increases downward (or rightward) and grid is right-handed."""
    centers = _build_centers(h_mat, rows, cols)
    v_row = centers[-1, 0] - centers[0, 0] if rows > 1 else np.array([0.0, 1.0])
    v_col = centers[0, -1] - centers[0, 0] if cols > 1 else np.array([1.0, 0.0])

    flip_row = False
    flip_col = False

    # Prefer rows progressing downward in image space; break horizontal tie left-to-right.
    if v_row[1] < -1e-3 or (abs(v_row[1]) <= 1e-3 and v_row[0] < -1e-3):
        flip_row = True

    # Right-handedness: when looking along increasing row (down), increasing col points right.
    # cross = v_col.x * v_row.y - v_col.y * v_row.x should be > 0.
    cross = float(v_col[0] * v_row[1] - v_col[1] * v_row[0])
    if flip_row:
        cross = -cross
    if cross < 0.0:
        flip_col = True

    if not flip_row and not flip_col:
        return h_mat

    remap = np.eye(3, dtype=np.float64)
    if flip_col:
        remap[0, 0] = -1.0
        remap[0, 2] = float(cols - 1)
    if flip_row:
        remap[1, 1] = -1.0
        remap[1, 2] = float(rows - 1)

    out = h_mat @ remap
    if abs(out[2, 2]) > 1e-12:
        out = out / out[2, 2]
    return out


def _estimate_grid_spacings(centers: np.ndarray, rows: int, cols: int) -> Tuple[float, float]:
    row_steps: List[float] = []
    if rows > 1:
        diffs = centers[1:, :, :] - centers[:-1, :, :]
        row_steps = np.linalg.norm(diffs, axis=2).ravel().tolist()
    col_steps: List[float] = []
    if cols > 1:
        diffs = centers[:, 1:, :] - centers[:, :-1, :]
        col_steps = np.linalg.norm(diffs, axis=2).ravel().tolist()
    s_row = float(np.median(row_steps)) if row_steps else 0.0
    s_col = float(np.median(col_steps)) if col_steps else 0.0
    return s_row, s_col


def _occupied_outer_check(
    pts: np.ndarray,
    inv_h: np.ndarray,
    centers_h_w: float,
    rows: int,
    cols: int,
    max_distance: float = 0.52,
) -> Tuple[Dict[Slot, int], bool, str]:
    """Map points through inv_h and check whether all outer rows and columns are occupied."""
    uv, w = _project_points(inv_h, pts)
    slot_pts: Dict[Slot, Tuple[float, int]] = {}
    for idx in range(pts.shape[0]):
        if abs(w[idx]) < 1e-9 or (centers_h_w != 0.0 and w[idx] * centers_h_w <= 0.0):
            continue
        col_f, row_f = float(uv[idx, 0]), float(uv[idx, 1])
        r = int(round(row_f))
        c = int(round(col_f))
        if not (0 <= r < rows and 0 <= c < cols):
            continue
        dist = math.hypot(col_f - c, row_f - r)
        if dist > max_distance:
            continue
        prev = slot_pts.get((r, c))
        if prev is None or dist < prev[0]:
            slot_pts[(r, c)] = (dist, idx)

    occ = {slot: idx for slot, (_, idx) in slot_pts.items()}
    occ_rows = {r for r, _ in occ}
    occ_cols = {c for _, c in occ}

    missing_outer: List[str] = []
    if 0 not in occ_rows:
        missing_outer.append("first row")
    if (rows - 1) not in occ_rows:
        missing_outer.append("last row")
    if 0 not in occ_cols:
        missing_outer.append("first column")
    if (cols - 1) not in occ_cols:
        missing_outer.append("last column")

    if missing_outer:
        joined = ", ".join(missing_outer)
        return (
            occ,
            True,
            f"Grid position is ambiguous: {joined} has neither lid nor hole",
        )
    return occ, False, ""


def _default_min_points(rows: int, cols: int) -> int:
    total = rows * cols
    if total >= 12:
        return max(6, int(math.ceil(0.5 * total)))
    return max(4, total - 1)


def flip_grid_fit(fit: GridFit, flip_180: bool = False, rot90_k: int = 0) -> GridFit:
    """Return a GridFit with its slot indexing rotated by 180° (or k*90° for square grids)."""
    if not fit.ok or fit.homography is None:
        return fit
    rows, cols = fit.rows, fit.cols
    k = rot90_k % 4
    if flip_180:
        k = (k + 2) % 4
    if k == 0:
        return fit
    if k in (1, 3) and rows != cols:
        raise ValueError("90-degree grid flip is only valid for square grids")

    # Map new (col', row') -> old (col, row).
    if k == 2:
        remap = np.array(
            [
                [-1.0, 0.0, float(cols - 1)],
                [0.0, -1.0, float(rows - 1)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    elif k == 1:
        remap = np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, float(rows - 1)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:  # k == 3
        remap = np.array(
            [
                [0.0, -1.0, float(cols - 1)],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    new_h = fit.homography @ remap
    if abs(new_h[2, 2]) > 1e-12:
        new_h = new_h / new_h[2, 2]
    try:
        new_inv = np.linalg.inv(new_h)
    except np.linalg.LinAlgError:
        return fit

    new_centers = _build_centers(new_h, rows, cols)
    s_row, s_col = _estimate_grid_spacings(new_centers, rows, cols)
    return GridFit(
        ok=True,
        rows=rows,
        cols=cols,
        homography=new_h,
        inv_homography=new_inv,
        centers=new_centers,
        spacing_row=s_row,
        spacing_col=s_col,
        ambiguous=fit.ambiguous,
        reason=fit.reason,
    )


def fit_grid(
    points: Sequence[Tuple[float, float]],
    rows: int = 10,
    cols: int = 5,
    min_points: Optional[int] = None,
) -> GridFit:
    """Fit a rows x cols perspective grid to 2D (x, y) lid and empty-slot centres.

    Handles any rotation, slight perspective, uneven rows, and isolated extra lids.
    Returns ok=False with a clear reason if there are too few points or if an outer
    row/column has no detections (making the grid position ambiguous).
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"rows and cols must be >= 1, got {rows}x{cols}")

    if min_points is None:
        min_points = _default_min_points(rows, cols)

    pts_arr = np.asarray(points, dtype=np.float64)
    if pts_arr.size == 0:
        pts_arr = np.empty((0, 2), dtype=np.float64)
    elif pts_arr.ndim != 2 or pts_arr.shape[1] != 2:
        raise ValueError(f"points must be a sequence of (x, y) pairs, got shape {pts_arr.shape}")

    finite_mask = np.all(np.isfinite(pts_arr), axis=1)
    pts = pts_arr[finite_mask]
    n = pts.shape[0]
    if n < min_points:
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason=f"Too few points to fit {rows}x{cols} grid: found {n}, need at least {min_points}",
        )

    # Pairwise Euclidean distance matrix.
    diffs = pts[None, :, :] - pts[:, None, :]
    dist_matrix = np.linalg.norm(diffs, axis=2)
    np.fill_diagonal(dist_matrix, np.inf)

    d0 = _estimate_base_spacing(dist_matrix)
    if not math.isfinite(d0) or d0 <= 1e-6:
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason="Points are too close together to fit a grid",
        )

    u1, u2 = _estimate_axes(pts, dist_matrix, d0)
    d1, d2 = _estimate_axis_pitches(pts, dist_matrix, d0, u1, u2)

    components = _build_lattice_components(pts, u1, u2, d1, d2)
    merged = _merge_components(pts, components, u1, u2, d1, d2)
    if len(merged) < min(4, min_points):
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason=f"Could not form a regular {rows}x{cols} lattice from {n} points",
        )

    occupied = set(merged.values())
    g1_vals = [c[0] for c in occupied]
    g2_vals = [c[1] for c in occupied]
    span1 = max(g1_vals) - min(g1_vals) + 1
    span2 = max(g2_vals) - min(g2_vals) + 1

    # Choose orientation: (axis1=rows, axis2=cols) vs (axis1=cols, axis2=rows).
    count_a, origins_a = _best_windows(occupied, rows, cols)
    if rows == cols:
        count_b, origins_b = -1, []
    else:
        count_b, origins_b = _best_windows(occupied, cols, rows)

    if count_b > count_a:
        axis_map = "swap"  # g2 -> row, g1 -> col
        best_count = count_b
        best_origins = origins_b
        win_row_span, win_col_span = span2, span1
    elif count_a > count_b:
        axis_map = "direct"  # g1 -> row, g2 -> col
        best_count = count_a
        best_origins = origins_a
        win_row_span, win_col_span = span1, span2
    else:
        # Tie (e.g. square grid or severely incomplete box): pick orientation matching span shape.
        err_a = abs(span1 - rows) + abs(span2 - cols)
        err_b = abs(span1 - cols) + abs(span2 - rows)
        if rows != cols and err_b < err_a:
            axis_map = "swap"
            best_count = count_b
            best_origins = origins_b
            win_row_span, win_col_span = span2, span1
        else:
            axis_map = "direct"
            best_count = count_a
            best_origins = origins_a
            win_row_span, win_col_span = span1, span2

    if best_count < min(4, min_points):
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason=f"Too few lattice points inside {rows}x{cols} grid (matched {best_count})",
        )

    if len(best_origins) > 1:
        parts = []
        if win_row_span < rows:
            parts.append("outer row")
        if win_col_span < cols:
            parts.append("outer column")
        if not parts:
            parts.append("box boundary")
        missing_desc = " and ".join(parts)
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            ambiguous=True,
            reason=(
                f"Grid position is ambiguous: {missing_desc} has neither lid nor hole "
                f"(detected {win_row_span}x{win_col_span} inside {rows}x{cols})"
            ),
        )

    o1, o2 = best_origins[0]
    if axis_map == "direct":
        win_h, win_w = rows, cols
        pairs = [
            ((g1 - o1, g2 - o2), idx)
            for idx, (g1, g2) in merged.items()
            if o1 <= g1 < o1 + win_h and o2 <= g2 < o2 + win_w
        ]
    else:
        win_h, win_w = cols, rows
        pairs = [
            ((g2 - o2, g1 - o1), idx)
            for idx, (g1, g2) in merged.items()
            if o1 <= g1 < o1 + win_h and o2 <= g2 < o2 + win_w
        ]

    grid_rc = np.array([rc for rc, _ in pairs], dtype=np.float64)
    img_xy = np.array([pts[idx] for _, idx in pairs], dtype=np.float64)
    reproj_thr = max(4.0, 0.45 * min(d1, d2))

    h_mat = _fit_homography_from_pairs(grid_rc, img_xy, reproj_thr)
    if h_mat is None:
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason=f"Could not fit perspective homography for {rows}x{cols} grid",
        )

    h_mat = _canonicalize_homography(h_mat, rows, cols)
    try:
        inv_h = np.linalg.inv(h_mat)
    except np.linalg.LinAlgError:
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            reason="Fitted grid transform is singular",
        )

    # Second pass: re-project ALL input points so any jittery point missed by BFS is included.
    center_grid = np.array([[0.5 * (cols - 1), 0.5 * (rows - 1)]], dtype=np.float64)
    _, center_w_arr = _project_points(inv_h, _project_points(h_mat, center_grid)[0])
    center_w = float(center_w_arr[0])

    occ_map, ambiguous, amb_reason = _occupied_outer_check(pts, inv_h, center_w, rows, cols)
    if len(occ_map) > len(pairs) and len(occ_map) >= 4:
        refit_rc = np.array(list(occ_map.keys()), dtype=np.float64)
        refit_xy = np.array([pts[idx] for idx in occ_map.values()], dtype=np.float64)
        h_refit = _fit_homography_from_pairs(refit_rc, refit_xy, reproj_thr)
        if h_refit is not None:
            h_refit = _canonicalize_homography(h_refit, rows, cols)
            try:
                inv_refit = np.linalg.inv(h_refit)
            except np.linalg.LinAlgError:
                inv_refit = None
            if inv_refit is not None:
                h_mat, inv_h = h_refit, inv_refit
                _, center_w_arr = _project_points(inv_h, _project_points(h_mat, center_grid)[0])
                center_w = float(center_w_arr[0])
                occ_map, ambiguous, amb_reason = _occupied_outer_check(
                    pts, inv_h, center_w, rows, cols
                )

    centers = _build_centers(h_mat, rows, cols)
    s_row, s_col = _estimate_grid_spacings(centers, rows, cols)

    if ambiguous:
        return GridFit(
            ok=False,
            rows=rows,
            cols=cols,
            homography=h_mat,
            inv_homography=inv_h,
            centers=centers,
            spacing_row=s_row,
            spacing_col=s_col,
            ambiguous=True,
            reason=amb_reason,
        )

    return GridFit(
        ok=True,
        rows=rows,
        cols=cols,
        homography=h_mat,
        inv_homography=inv_h,
        centers=centers,
        spacing_row=s_row,
        spacing_col=s_col,
        ambiguous=False,
        reason=f"Fitted {rows}x{cols} grid ({len(occ_map)}/{rows * cols} slots occupied)",
    )


def _match_one_class_with_dist(
    indices: Sequence[int],
    detections: Sequence[Detection],
    inv_h: np.ndarray,
    center_w: float,
    rows: int,
    cols: int,
    max_distance: float,
) -> Tuple[Dict[int, Slot], Dict[int, float], Tuple[int, ...]]:
    """Assign detections of one class 1-to-1 to nearest grid slot within max_distance."""
    if not indices:
        return {}, {}, ()
    pts = np.array([[detections[i][1], detections[i][2]] for i in indices], dtype=np.float64)
    uv, w = _project_points(inv_h, pts)

    candidates: List[Tuple[float, float, int, Slot]] = []
    for pos, det_idx in enumerate(indices):
        if abs(w[pos]) < 1e-9 or (center_w != 0.0 and w[pos] * center_w <= 0.0):
            continue
        col_f, row_f = float(uv[pos, 0]), float(uv[pos, 1])
        r0 = int(round(row_f))
        c0 = int(round(col_f))
        conf = float(detections[det_idx][4])
        for r in range(max(0, r0 - 1), min(rows, r0 + 2)):
            for c in range(max(0, c0 - 1), min(cols, c0 + 2)):
                dist = math.hypot(col_f - c, row_f - r)
                if dist <= max_distance:
                    candidates.append((dist, -conf, det_idx, (r, c)))

    candidates.sort()
    used_dets: Set[int] = set()
    used_slots: Set[Slot] = set()
    mapping: Dict[int, Slot] = {}
    dist_map: Dict[int, float] = {}
    for dist, _, det_idx, slot in candidates:
        if det_idx in used_dets or slot in used_slots:
            continue
        used_dets.add(det_idx)
        used_slots.add(slot)
        mapping[det_idx] = slot
        dist_map[det_idx] = dist

    extras = tuple(sorted(i for i in indices if i not in used_dets))
    return mapping, dist_map, extras


def _match_one_class(
    indices: Sequence[int],
    detections: Sequence[Detection],
    inv_h: np.ndarray,
    center_w: float,
    rows: int,
    cols: int,
    max_distance: float,
) -> Tuple[Dict[int, Slot], Tuple[int, ...]]:
    mapping, _, extras = _match_one_class_with_dist(
        indices, detections, inv_h, center_w, rows, cols, max_distance
    )
    return mapping, extras


def assign(
    fit: GridFit,
    detections: Sequence[Detection],
    max_distance: float = 0.50,
    fill_distance: float = 0.35,
) -> GridAssignment:
    """Match lid and empty_slot detections to slots on a fitted grid.

    A lid counts as filling a slot only within ``fill_distance`` (default 0.35 of slot
    pitch). A lid between ``fill_distance`` and ``max_distance`` (default 0.50) marks
    that slot ``hidden`` rather than ``filled`` and is not counted as an extra lid.
    Lids beyond ``max_distance`` are returned in ``extra_lids``.
    If a slot receives both a lid and an empty_slot, it is marked ``hidden``.
    An outermost row or column holding no lid is accepted only when every one of its
    slots has a hole; otherwise ``ambiguous`` is set to True.
    """
    if fill_distance < 0.0 or max_distance < fill_distance:
        raise ValueError(
            f"Expected 0 <= fill_distance <= max_distance, got {fill_distance}, {max_distance}"
        )
    if not fit.ok or fit.homography is None or fit.inv_homography is None:
        return GridAssignment(
            ok=False,
            filled=(),
            empty=(),
            hidden=_all_slots(fit.rows, fit.cols),
            extra_lids=(),
            extra_holes=(),
            lid_to_slot={},
            hole_to_slot={},
            ambiguous=fit.ambiguous,
            reason=fit.reason or "Grid fit failed",
        )

    lid_indices = [i for i, d in enumerate(detections) if d[0] == "lid"]
    hole_indices = [i for i, d in enumerate(detections) if d[0] == "empty_slot"]

    center_grid = np.array([[0.5 * (fit.cols - 1), 0.5 * (fit.rows - 1)]], dtype=np.float64)
    center_xy, _ = _project_points(fit.homography, center_grid)
    _, center_w_arr = _project_points(fit.inv_homography, center_xy)
    center_w = float(center_w_arr[0])

    lid_to_slot, lid_dists, extra_lids = _match_one_class_with_dist(
        lid_indices, detections, fit.inv_homography, center_w, fit.rows, fit.cols, max_distance
    )
    hole_to_slot, _, extra_holes = _match_one_class_with_dist(
        hole_indices, detections, fit.inv_homography, center_w, fit.rows, fit.cols, max_distance
    )

    confident_lid_slots: Set[Slot] = {
        slot for det_idx, slot in lid_to_slot.items() if lid_dists[det_idx] <= fill_distance
    }
    borderline_lid_slots: Set[Slot] = {
        slot for det_idx, slot in lid_to_slot.items() if lid_dists[det_idx] > fill_distance
    }
    lid_slots = confident_lid_slots | borderline_lid_slots
    hole_slots = set(hole_to_slot.values())
    conflict_slots = lid_slots & hole_slots

    filled: List[Slot] = []
    empty: List[Slot] = []
    hidden: List[Slot] = []
    for r in range(fit.rows):
        for c in range(fit.cols):
            slot = (r, c)
            if slot in conflict_slots or slot in borderline_lid_slots:
                hidden.append(slot)
            elif slot in confident_lid_slots:
                filled.append(slot)
            elif slot in hole_slots:
                empty.append(slot)
            else:
                hidden.append(slot)

    outer_edges: Tuple[Tuple[str, Set[Slot]], ...] = (
        ("first row", {(0, c) for c in range(fit.cols)}),
        ("last row", {(fit.rows - 1, c) for c in range(fit.cols)}),
        ("first column", {(r, 0) for r in range(fit.rows)}),
        ("last column", {(r, fit.cols - 1) for r in range(fit.rows)}),
    )
    ambiguous_edges: List[str] = []
    for edge_name, edge_slots in outer_edges:
        if edge_slots & lid_slots:
            continue
        if edge_slots <= hole_slots:
            continue
        if edge_slots & hole_slots:
            ambiguous_edges.append(f"{edge_name} has no lid and not every slot has a hole")
        else:
            ambiguous_edges.append(f"{edge_name} has neither lid nor hole")

    ambiguous = bool(ambiguous_edges)
    reasons: List[str] = []
    if ambiguous:
        reasons.append(f"Grid position is ambiguous: {', '.join(ambiguous_edges)}")
    if conflict_slots:
        reasons.append(f"{len(conflict_slots)} slot(s) detected as both lid and hole")
    if borderline_lid_slots:
        reasons.append(
            f"{len(borderline_lid_slots)} lid(s) between {fill_distance:.2f} and {max_distance:.2f} of slot pitch"
        )
    if not reasons:
        reasons.append(
            f"{len(filled)} filled, {len(empty)} empty, {len(hidden)} hidden, {len(extra_lids)} extra"
        )

    return GridAssignment(
        ok=not ambiguous,
        filled=tuple(filled),
        empty=tuple(empty),
        hidden=tuple(hidden),
        extra_lids=extra_lids,
        extra_holes=extra_holes,
        lid_to_slot=lid_to_slot,
        hole_to_slot=hole_to_slot,
        ambiguous=ambiguous,
        reason="; ".join(reasons),
    )
