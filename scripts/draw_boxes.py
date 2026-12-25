"""Generate synthetic top-down open-box training images and YOLO labels.

Usage:
    python scripts/draw_boxes.py --output data/drawn --count 1500 --val 0.1 --seed 1
    python scripts/draw_boxes.py --output data/drawn --count 1500 --val 0.1 --seed 1 --overwrite --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CLASSES: Tuple[str, ...] = ("lid", "empty_slot")
CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

KINDS: Tuple[str, ...] = ("full", "missing", "sparse", "empty", "negative")
KIND_PROBS: Tuple[float, ...] = (0.25, 0.35, 0.25, 0.05, 0.10)

ROWS = 10
COLS = 5

# (width, height) pairs with long side 1280.
ASPECT_CHOICES: Tuple[Tuple[int, int], ...] = (
    (1280, 720),
    (720, 1280),
    (1280, 960),
    (960, 1280),
)
ASPECT_PROBS: Tuple[float, ...] = (0.50, 0.30, 0.12, 0.08)

# BGR wire colour pairs: yellow+black, white+white, blue+blue, red+black, grey.
WIRE_PAIRS: Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...] = (
    ((35, 212, 238), (34, 34, 36)),
    ((234, 236, 238), (226, 229, 234)),
    ((196, 98, 36), (178, 86, 30)),
    ((38, 42, 206), (34, 34, 36)),
    ((136, 139, 142), (124, 127, 131)),
)

SUMMARY_NAME = "draw_summary.json"
_DRAWN_IMG_RE = re.compile(r"^drawn_\d{5,}\.jpg$")
_DRAWN_LBL_RE = re.compile(r"^drawn_\d{5,}\.txt$")

Label = Tuple[str, float, float, float, float]


def _clamp_bgr(color: Sequence[float]) -> Tuple[int, int, int]:
    return (
        int(max(0, min(255, round(color[0])))),
        int(max(0, min(255, round(color[1])))),
        int(max(0, min(255, round(color[2])))),
    )


def _jitter_bgr(rng: np.random.Generator, base: Sequence[float], spread: float) -> Tuple[int, int, int]:
    delta = rng.uniform(-spread, spread, size=3)
    return _clamp_bgr((base[0] + delta[0], base[1] + delta[1], base[2] + delta[2]))


def _roi_bounds(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(w, int(math.ceil(x1)))
    iy1 = min(h, int(math.ceil(y1)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    return ix0, iy0, ix1, iy1


def _clip_box_and_inside_area(
    cx: float, cy: float, r: float, w: int, h: int
) -> Tuple[Optional[Tuple[float, float, float, float]], float, float]:
    total_area = math.pi * r * r
    ux0, uy0, ux1, uy1 = cx - r, cy - r, cx + r, cy + r
    cx0, cy0 = max(0.0, ux0), max(0.0, uy0)
    cx1, cy1 = min(float(w), ux1), min(float(h), uy1)
    if cx1 - cx0 < 2.0 or cy1 - cy0 < 2.0 or total_area <= 0.0:
        return None, 0.0, total_area

    # Fast path when the whole circle lies inside the frame.
    if ux0 >= 0.0 and uy0 >= 0.0 and ux1 <= w and uy1 <= h:
        inside_area = total_area
    else:
        bounds = _roi_bounds(cx0, cy0, cx1, cy1, w, h)
        if bounds is None:
            return None, 0.0, total_area
        ix0, iy0, ix1, iy1 = bounds
        xs = np.arange(ix0, ix1, dtype=np.float32)[None, :]
        ys = np.arange(iy0, iy1, dtype=np.float32)[:, None]
        inside_area = float(np.count_nonzero((xs - cx) ** 2 + (ys - cy) ** 2 <= r * r))

    box = (0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1), cx1 - cx0, cy1 - cy0)
    return box, inside_area, total_area


def _cylinder_side_polygon(
    bu: float, bv: float, br: float, tu: float, tv: float, tr: float
) -> Optional[np.ndarray]:
    """Convex hull polygon linking a projected base circle to its larger top lid circle."""
    dx, dy = tu - bu, tv - bv
    dc = math.hypot(dx, dy)
    if dc < 1e-4 or dc + br <= tr + 0.25:
        return None

    cos_a = max(-1.0, min(1.0, -(tr - br) / dc))
    theta_u = math.atan2(dy, dx)
    alpha = math.acos(cos_a)

    # Trace back arc of the base circle (away from the lid), then connect to the two lid tangent points.
    angles = np.linspace(theta_u + alpha, theta_u + 2.0 * math.pi - alpha, 11)
    bx = bu + br * np.cos(angles)
    by = bv + br * np.sin(angles)

    t2x = tu + tr * math.cos(theta_u - alpha)
    t2y = tv + tr * math.sin(theta_u - alpha)
    t1x = tu + tr * math.cos(theta_u + alpha)
    t1y = tv + tr * math.sin(theta_u + alpha)

    xs = np.concatenate([bx, [t2x, t1x]])
    ys = np.concatenate([by, [t2y, t1y]])
    return np.round(np.stack([xs, ys], axis=1)).astype(np.int32)


def _bezier_points(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    n: int = 20,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    omt = 1.0 - t
    pts = (
        (omt**3) * np.array(p0, dtype=np.float32)
        + 3.0 * (omt**2) * t * np.array(p1, dtype=np.float32)
        + 3.0 * omt * (t**2) * np.array(p2, dtype=np.float32)
        + (t**3) * np.array(p3, dtype=np.float32)
    )
    return np.round(pts).astype(np.int32)


def _lowfreq_noise(rng: np.random.Generator, w: int, h: int, divisor: int, std: float) -> np.ndarray:
    sw = max(4, w // divisor)
    sh = max(4, h // divisor)
    small = rng.standard_normal((sh, sw), dtype=np.float32) * np.float32(std)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _make_background(rng: np.random.Generator, w: int, h: int) -> Tuple[np.ndarray, str]:
    kind = str(
        rng.choice(
            ("dark_belt", "dark_granite", "wood", "painted_floor", "grey_table", "light_table"),
            p=(0.30, 0.14, 0.14, 0.14, 0.14, 0.14),
        )
    )
    if kind == "dark_belt":
        palette = rng.choice(
            np.array([[72, 42, 28], [58, 36, 26], [42, 42, 44], [52, 48, 44], [64, 52, 34]], dtype=np.float32)
        )
        base = np.broadcast_to(palette + rng.uniform(-10, 10, size=3).astype(np.float32), (h, w, 3)).copy()
        # Subtle belt/cloth weave.
        if rng.random() < 0.7:
            freq = float(rng.uniform(0.35, 0.9))
            if rng.random() < 0.5:
                stripe = (np.sin(np.arange(h, dtype=np.float32) * freq) * float(rng.uniform(2.0, 5.5)))[:, None, None]
            else:
                stripe = (np.sin(np.arange(w, dtype=np.float32) * freq) * float(rng.uniform(2.0, 5.5)))[None, :, None]
            base += stripe
        base += _lowfreq_noise(rng, w, h, 18, 9.0)[:, :, None]
    elif kind == "dark_granite":
        val = float(rng.uniform(35, 78))
        base = np.full((h, w, 3), (val, val + rng.uniform(-4, 4), val + rng.uniform(-5, 5)), dtype=np.float32)
        base += _lowfreq_noise(rng, w, h, 24, 10.0)[:, :, None]
        speck_field = rng.random((h // 2, w // 2), dtype=np.float32)
        speck_full = cv2.resize(speck_field, (w, h), interpolation=cv2.INTER_NEAREST)
        bright_mask = speck_full > rng.uniform(0.90, 0.955)
        dark_mask = speck_full < rng.uniform(0.06, 0.14)
        base[bright_mask] += rng.uniform(40, 115, size=3).astype(np.float32)
        base[dark_mask] *= 0.45
    elif kind == "wood":
        palette = rng.choice(
            np.array([[68, 108, 152], [58, 96, 138], [86, 132, 178], [46, 72, 108]], dtype=np.float32)
        )
        base = np.broadcast_to(palette + rng.uniform(-12, 12, size=3).astype(np.float32), (h, w, 3)).copy()
        horizontal = rng.random() < 0.65
        if horizontal:
            grain = cv2.resize(
                rng.standard_normal((max(16, h // 4), max(8, w // 64)), dtype=np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            ys = np.arange(h, dtype=np.float32)[:, None]
            rings = np.sin(ys * float(rng.uniform(0.08, 0.25)) + grain * 2.2)
        else:
            grain = cv2.resize(
                rng.standard_normal((max(8, h // 64), max(16, w // 4)), dtype=np.float32),
                (w, h),
                interpolation=cv2.INTER_LINEAR,
            )
            xs = np.arange(w, dtype=np.float32)[None, :]
            rings = np.sin(xs * float(rng.uniform(0.08, 0.25)) + grain * 2.2)
        base += (rings * float(rng.uniform(10.0, 22.0)) + grain * 7.0)[:, :, None]
        # Occasional plank seam.
        if rng.random() < 0.55:
            pos = int(rng.uniform(0.2, 0.8) * (h if horizontal else w))
            if horizontal:
                base[max(0, pos - 1) : pos + 2, :] *= 0.58
            else:
                base[:, max(0, pos - 1) : pos + 2] *= 0.58
    elif kind == "painted_floor":
        palette = rng.choice(
            np.array([[108, 118, 104], [122, 112, 98], [92, 112, 132], [116, 120, 122]], dtype=np.float32)
        )
        base = np.broadcast_to(palette + rng.uniform(-16, 16, size=3).astype(np.float32), (h, w, 3)).copy()
        base += _lowfreq_noise(rng, w, h, 20, 14.0)[:, :, None]
        base += _lowfreq_noise(rng, w, h, 6, 5.0)[:, :, None]
    elif kind == "grey_table":
        val = float(rng.uniform(105, 162))
        tint = rng.uniform(-8, 8, size=3).astype(np.float32)
        base = np.broadcast_to(np.array([val, val, val], dtype=np.float32) + tint, (h, w, 3)).copy()
        base += _lowfreq_noise(rng, w, h, 28, 8.0)[:, :, None]
    else:  # light_table
        val = float(rng.uniform(182, 228))
        tint = rng.uniform(-10, 10, size=3).astype(np.float32)
        base = np.broadcast_to(np.array([val, val, val], dtype=np.float32) + tint, (h, w, 3)).copy()
        base += _lowfreq_noise(rng, w, h, 26, 7.0)[:, :, None]

    # Fine surface grain (single channel keeps this fast).
    base += _lowfreq_noise(rng, w, h, 2, float(rng.uniform(2.0, 5.5)))[:, :, None]
    img = np.clip(base, 0, 255).astype(np.uint8)

    # Random dark or bright distractor objects on the background.
    n_obj = int(rng.integers(0, 6))
    for _ in range(n_obj):
        bright = bool(rng.random() < 0.45)
        shade = int(rng.uniform(175, 240)) if bright else int(rng.uniform(15, 70))
        color = _jitter_bgr(rng, (shade, shade, shade), 20.0)
        cx = int(rng.uniform(0, w))
        cy = int(rng.uniform(0, h))
        shape = int(rng.integers(0, 3))
        if shape == 0:
            rw = int(rng.uniform(16, 110))
            rh = int(rng.uniform(12, 80))
            angle = float(rng.uniform(0, 180))
            rect = ((cx, cy), (rw, rh), angle)
            pts = np.round(cv2.boxPoints(rect)).astype(np.int32)
            cv2.fillConvexPoly(img, pts, color, cv2.LINE_AA)
        elif shape == 1:
            r = int(rng.uniform(8, 36))
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        else:
            x2 = int(cx + rng.uniform(-180, 180))
            y2 = int(cy + rng.uniform(-180, 180))
            cv2.line(img, (cx, cy), (x2, y2), color, int(rng.uniform(2, 10)), cv2.LINE_AA)

    return img, kind


def _make_cardboard_color(rng: np.random.Generator) -> np.ndarray:
    # Realistic kraft cardboard ranges from dark wet-brown to pale tan.
    r = float(rng.uniform(118, 198))
    g = r * float(rng.uniform(0.70, 0.84))
    b = r * float(rng.uniform(0.42, 0.62))
    return np.array([b, g, r], dtype=np.float32)


def _fill_cardboard_poly(
    img: np.ndarray,
    pts: np.ndarray,
    base_bgr: np.ndarray,
    axis_u: float,
    axis_v: float,
    corr_freq: float,
    corr_amp: float,
    mottle: np.ndarray,
    light_vec: Tuple[float, float],
    shade: float = 1.0,
    edge_bgr: Optional[Tuple[int, int, int]] = None,
    edge_thick: int = 1,
) -> None:
    h, w = img.shape[:2]
    bounds = _roi_bounds(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(), w, h)
    if bounds is None:
        return
    x0, y0, x1, y1 = bounds
    local_pts = pts - np.array([[x0, y0]], dtype=np.int32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, local_pts, 255)
    sel = mask > 0
    if not np.any(sel):
        return

    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    corr = np.sin((xs * axis_u + ys * axis_v) * corr_freq) * corr_amp
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    span = max(20.0, 0.5 * math.hypot(x1 - x0, y1 - y0))
    grad = (((xs - cx) * light_vec[0] + (ys - cy) * light_vec[1]) / span) * 14.0
    delta = (corr + mottle[y0:y1, x0:x1] + grad)[:, :, None]

    patch = np.clip(base_bgr[None, None, :] * shade + delta, 0, 255).astype(np.uint8)
    roi = img[y0:y1, x0:x1]
    roi[sel] = patch[sel]

    if edge_bgr is not None:
        cv2.polylines(img, [pts], True, edge_bgr, edge_thick, cv2.LINE_AA)


def _draw_open_box(
    img: np.ndarray,
    rng: np.random.Generator,
    proj,
    L: float,
    W_box: float,
    rim_h: float,
    cardboard_bgr: np.ndarray,
    mottle: np.ndarray,
    axis_u: float,
    axis_v: float,
    light_vec: Tuple[float, float],
    cos_t: float,
    sin_t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw outer drop shadow, flaps, inner walls, floor and bottom seam lines."""
    h, w = img.shape[:2]
    corr_freq = float(rng.uniform(0.65, 1.35))
    corr_amp = float(rng.uniform(2.0, 7.0))

    floor_local = [(-L / 2, -W_box / 2), (L / 2, -W_box / 2), (L / 2, W_box / 2), (-L / 2, W_box / 2)]
    floor_pts = np.round([proj(x, y, 0.0)[:2] for x, y in floor_local]).astype(np.int32)
    rim_pts = np.round([proj(x, y, rim_h)[:2] for x, y in floor_local]).astype(np.int32)

    # Outer box flaps (trapezoids of varied sizes, lighter or darker than the inside).
    out_normals = ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
    tangents = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    flap_polys: List[Tuple[np.ndarray, float, bool]] = []

    for i in range(4):
        p_a = floor_local[i]
        p_b = floor_local[(i + 1) % 4]
        nx, ny = out_normals[i]
        tx, ty = tangents[i]
        is_long = i in (0, 2)
        edge_len = L if is_long else W_box
        flap_len = float(rng.uniform(0.36, 0.88) if is_long else rng.uniform(0.26, 0.70)) * W_box
        skew_a = float(rng.uniform(-0.10, 0.10)) * edge_len
        skew_b = float(rng.uniform(-0.10, 0.10)) * edge_len
        ext_a = flap_len * float(rng.uniform(0.88, 1.06))
        ext_b = flap_len * float(rng.uniform(0.88, 1.06))
        z_outer = max(0.25, rim_h + float(rng.uniform(-0.6, 0.45)))

        oa = (p_a[0] + nx * ext_a + tx * skew_a, p_a[1] + ny * ext_a + ty * skew_a)
        ob = (p_b[0] + nx * ext_b + tx * skew_b, p_b[1] + ny * ext_b + ty * skew_b)
        poly = np.round(
            [
                proj(p_a[0], p_a[1], rim_h)[:2],
                proj(p_b[0], p_b[1], rim_h)[:2],
                proj(ob[0], ob[1], z_outer)[:2],
                proj(oa[0], oa[1], z_outer)[:2],
            ]
        ).astype(np.int32)
        # Normal aligned with light gives subtle directional shading.
        wnx = nx * cos_t - ny * sin_t
        wny = nx * sin_t + ny * cos_t
        shade = float(rng.uniform(0.76, 1.24)) + 0.08 * (wnx * light_vec[0] + wny * light_vec[1])
        flap_polys.append((poly, max(0.55, min(1.38, shade)), is_long))

    # Soft cast shadow beneath box and flaps onto the background.
    sh_mask = np.full((h // 4, w // 4), 255, dtype=np.uint8)
    sx = -light_vec[0] * float(rng.uniform(6, 16))
    sy = -light_vec[1] * float(rng.uniform(6, 16))
    shift = np.array([[sx, sy]], dtype=np.float32)
    shadow_val = int(rng.uniform(135, 195))
    for poly, _, _ in flap_polys:
        sp = np.round((poly.astype(np.float32) + shift) * 0.25).astype(np.int32)
        cv2.fillConvexPoly(sh_mask, sp, shadow_val)
    rp = np.round((rim_pts.astype(np.float32) + shift) * 0.25).astype(np.int32)
    cv2.fillConvexPoly(sh_mask, rp, max(105, shadow_val - 25))
    sh_mask = cv2.GaussianBlur(sh_mask, (0, 0), sigmaX=3.2)
    sh_full = cv2.resize(sh_mask, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)
    img[:] = np.clip(img.astype(np.float32) * sh_full[:, :, None], 0, 255).astype(np.uint8)

    # Render flaps (corrugation either along or across the fold).
    for poly, shade, is_long in flap_polys:
        fu, fv = (axis_u, axis_v) if (rng.random() < 0.5) else (-axis_v, axis_u)
        edge_col = _clamp_bgr(cardboard_bgr * max(0.5, shade - 0.14))
        _fill_cardboard_poly(
            img,
            poly,
            cardboard_bgr,
            fu,
            fv,
            corr_freq,
            corr_amp,
            mottle,
            light_vec,
            shade=shade,
            edge_bgr=edge_col,
            edge_thick=2,
        )
        # Subtle crease line near the fold or mid-flap.
        if rng.random() < 0.75:
            t = float(rng.uniform(0.18, 0.75))
            c0 = tuple(np.round(poly[0] * (1 - t) + poly[3] * t).astype(int))
            c1 = tuple(np.round(poly[1] * (1 - t) + poly[2] * t).astype(int))
            cv2.line(img, c0, c1, _clamp_bgr(cardboard_bgr * (shade - 0.12)), int(rng.integers(1, 3)), cv2.LINE_AA)
        # Occasional packing tape strip across long flap.
        if is_long and rng.random() < 0.25:
            t0 = float(rng.uniform(0.2, 0.45))
            t1 = min(0.88, t0 + float(rng.uniform(0.08, 0.16)))
            tape_pts = np.round(
                [
                    poly[0] * (1 - t0) + poly[1] * t0,
                    poly[0] * (1 - t1) + poly[1] * t1,
                    poly[3] * (1 - t1) + poly[2] * t1,
                    poly[3] * (1 - t0) + poly[2] * t0,
                ]
            ).astype(np.int32)
            tape_col = _clamp_bgr(cardboard_bgr * (shade + 0.18) + np.array([14, 12, 8]))
            overlay = img.copy()
            cv2.fillConvexPoly(overlay, tape_pts, tape_col)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, img)

    # Box interior floor (darker than outside flaps).
    floor_shade = float(rng.uniform(0.56, 0.80))
    _fill_cardboard_poly(
        img,
        floor_pts,
        cardboard_bgr,
        axis_u,
        axis_v,
        corr_freq * 0.9,
        corr_amp * 0.7,
        mottle,
        light_vec,
        shade=floor_shade,
    )

    # Floor bottom-flap seam lines (prominent in sparse and empty boxes).
    seam_col = _clamp_bgr(cardboard_bgr * (floor_shade * 0.46))
    highlight_col = _clamp_bgr(cardboard_bgr * (floor_shade * 1.12))
    gap = float(rng.uniform(-0.06, 0.06))
    s0 = tuple(int(v) for v in np.round(proj(-L / 2 + 0.05, gap, 0.0)[:2]))
    s1 = tuple(int(v) for v in np.round(proj(L / 2 - 0.05, gap, 0.0)[:2]))
    cv2.line(img, (s0[0] + 1, s0[1] + 1), (s1[0] + 1, s1[1] + 1), highlight_col, 1, cv2.LINE_AA)
    cv2.line(img, s0, s1, seam_col, int(rng.integers(2, 4)), cv2.LINE_AA)
    # Cross seam lines near ends representing folded minor flaps beneath major flaps.
    for x_frac in (-0.28, 0.28):
        xx = L * x_frac + float(rng.uniform(-0.2, 0.2))
        e0 = tuple(int(v) for v in np.round(proj(xx, -W_box / 2 + 0.05, 0.0)[:2]))
        e1 = tuple(int(v) for v in np.round(proj(xx, W_box / 2 - 0.05, 0.0)[:2]))
        cv2.line(img, e0, e1, _clamp_bgr(cardboard_bgr * (floor_shade * 0.65)), 1, cv2.LINE_AA)

    # Inner walls connecting floor to rim.
    for i in range(4):
        j = (i + 1) % 4
        wall_poly = np.array([floor_pts[i], floor_pts[j], rim_pts[j], rim_pts[i]], dtype=np.int32)
        nx, ny = out_normals[i]
        # Inward normal faces the interior light.
        wnx = -(nx * cos_t - ny * sin_t)
        wny = -(nx * sin_t + ny * cos_t)
        wall_shade = floor_shade + 0.20 + 0.14 * (wnx * light_vec[0] + wny * light_vec[1])
        _fill_cardboard_poly(
            img,
            wall_poly,
            cardboard_bgr,
            axis_u,
            axis_v,
            corr_freq,
            corr_amp * 0.8,
            mottle,
            light_vec,
            shade=max(0.42, min(1.08, wall_shade)),
            edge_bgr=_clamp_bgr(cardboard_bgr * 0.48),
            edge_thick=1,
        )

    # Corrugated top rim border.
    rim_col = _clamp_bgr(cardboard_bgr * float(rng.uniform(0.95, 1.18)))
    cv2.polylines(img, [rim_pts], True, _clamp_bgr(cardboard_bgr * 0.42), 4, cv2.LINE_AA)
    cv2.polylines(img, [rim_pts], True, rim_col, 2, cv2.LINE_AA)

    return floor_pts, rim_pts


def _draw_empty_slot(
    img: np.ndarray,
    bu: float,
    bv: float,
    br: float,
    floor_bgr: np.ndarray,
) -> None:
    """Dark shadowed cavity on the box floor shifted toward camera centre by perspective."""
    h, w = img.shape[:2]
    hr = max(3, int(round(br * 1.18)))
    bounds = _roi_bounds(bu - hr, bv - hr, bu + hr, bv + hr, w, h)
    if bounds is None:
        return
    x0, y0, x1, y1 = bounds
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]
    dist = np.sqrt((xs - bu) ** 2 + (ys - bv) ** 2) / max(1.0, float(hr))
    inside = dist <= 1.0
    if not np.any(inside):
        return
    # Deep dark edge fading to dimly lit brown cardboard floor inside the hole.
    roi = img[y0:y1, x0:x1].astype(np.float32)
    deep_floor = floor_bgr * 0.42
    # Slightly darker near the outer edge where neighbours cast tight shadows.
    factor = np.clip(0.32 + 0.55 * (1.0 - dist**1.8), 0.14, 0.85)[:, :, None]
    hole_rgb = deep_floor[None, None, :] * factor
    blend = np.clip((1.0 - dist) * 3.5, 0.0, 1.0)[:, :, None]
    out = roi * (1.0 - blend) + hole_rgb * blend
    img[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def _draw_capacitor(
    img: np.ndarray,
    owner_lid: np.ndarray,
    owner_empty: np.ndarray,
    slot_id: int,
    bu: float,
    bv: float,
    br: float,
    tu: float,
    tv: float,
    tr: float,
    side_base: np.ndarray,
    lid_delta: float,
    light_vec: Tuple[float, float],
    rng: np.random.Generator,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Draw cylinder side hull + top lid + holes, updating visibility owner masks."""
    h, w = img.shape[:2]

    # Ambient occlusion ring near base so gaps between cans read dark brown/black.
    cv2.circle(img, (int(round(bu)), int(round(bv))), max(2, int(round(br * 1.18))), (14, 12, 10), -1, cv2.LINE_AA)

    side_poly = _cylinder_side_polygon(bu, bv, br, tu, tv, tr)
    if side_poly is not None:
        # Update owner masks: side occludes earlier lids and empty slots.
        cv2.fillConvexPoly(owner_lid, side_poly, 0, cv2.LINE_8)
        cv2.fillConvexPoly(owner_empty, side_poly, 0, cv2.LINE_8)

        bounds = _roi_bounds(
            side_poly[:, 0].min(), side_poly[:, 1].min(), side_poly[:, 0].max(), side_poly[:, 1].max(), w, h
        )
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            local_poly = side_poly - np.array([[x0, y0]], dtype=np.int32)
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillConvexPoly(mask, local_poly, 255)
            sel = mask > 0
            if np.any(sel):
                xs = np.arange(x0, x1, dtype=np.float32)[None, :]
                ys = np.arange(y0, y1, dtype=np.float32)[:, None]
                ax, ay = tu - bu, tv - bv
                alen = max(1.0, math.hypot(ax, ay))
                ux, uy = ax / alen, ay / alen
                px, py = -uy, ux

                # Shading along height (darker deep in the box) and across circumference (curved roll-off).
                t_along = np.clip(((xs - bu) * ux + (ys - bv) * uy) / alen, 0.0, 1.0)
                t_across = np.clip(((xs - bu) * px + (ys - bv) * py) / max(1.0, tr), -1.0, 1.0)
                side_light = light_vec[0] * px + light_vec[1] * py
                shade = (
                    0.70
                    + 0.28 * t_along
                    - 0.16 * (t_across**2)
                    + 0.11 * t_across * side_light
                )
                patch = np.clip(side_base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)

                # Faint grey print bands on taller visible sides.
                if alen >= 8.0 and rng.random() < 0.55:
                    n_lines = int(rng.integers(1, 4))
                    for _ in range(n_lines):
                        tl = float(rng.uniform(0.22, 0.78))
                        line_mask = (np.abs(t_along - tl) < float(rng.uniform(0.03, 0.07))) & (
                            np.abs(t_across) < float(rng.uniform(0.35, 0.78))
                        )
                        patch[line_mask] = np.clip(
                            patch[line_mask].astype(np.float32) * float(rng.uniform(0.68, 0.85)), 0, 255
                        ).astype(np.uint8)

                roi = img[y0:y1, x0:x1]
                roi[sel] = patch[sel]
        cv2.polylines(img, [side_poly], True, _clamp_bgr(side_base * 0.62), 1, cv2.LINE_AA)

    # Top lid disc (nearly white 190..250, slightly lighter or darker than side).
    lid_val = float(np.clip(float(side_base.mean()) + lid_delta, 190.0, 250.0))
    lid_base = side_base + (lid_val - float(side_base.mean()))
    lid_base = np.clip(lid_base, 185.0, 252.0)

    itu, itv, itr = int(round(tu)), int(round(tv)), max(2, int(round(tr)))
    # Mark owner masks before drawing holes (holes are part of the lid itself).
    if slot_id > 0:
        cv2.circle(owner_lid, (itu, itv), itr, int(slot_id), -1, cv2.LINE_8)
    cv2.circle(owner_empty, (itu, itv), itr, 0, -1, cv2.LINE_8)

    bounds = _roi_bounds(tu - itr - 1, tv - itr - 1, tu + itr + 1, tv + itr + 1, w, h)
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        xs = np.arange(x0, x1, dtype=np.float32)[None, :]
        ys = np.arange(y0, y1, dtype=np.float32)[:, None]
        dx = (xs - tu) / max(1.0, tr)
        dy = (ys - tv) / max(1.0, tr)
        r2 = dx * dx + dy * dy
        inside = r2 <= 1.0
        if np.any(inside):
            # Subtle dome/soft shading along the light vector + gentle rim darkening.
            shade = 1.0 + 0.065 * (dx * light_vec[0] + dy * light_vec[1]) - 0.055 * (r2**2)
            patch = np.clip(lid_base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
            roi = img[y0:y1, x0:x1]
            roi[inside] = patch[inside]

    # Thin outer rim line and optional faint inner bevel.
    cv2.circle(img, (itu, itv), itr, _clamp_bgr(lid_base * 0.64), 1, cv2.LINE_AA)
    if itr >= 18 and rng.random() < 0.65:
        cv2.circle(img, (itu, itv), max(2, int(round(tr * 0.88))), _clamp_bgr(lid_base * 0.88), 1, cv2.LINE_AA)

    # Random lid orientation for holes and optional raised bar.
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    ca, sa = math.cos(ang), math.sin(ang)

    # Optional molded raised bar across or beside the holes.
    if itr >= 12 and rng.random() < 0.45:
        bar_len = tr * float(rng.uniform(0.45, 0.78))
        bar_half_w = max(1.5, tr * float(rng.uniform(0.06, 0.11)))
        bar_off = tr * float(rng.choice((-0.34, 0.0, 0.34)))
        bx0 = tu + sa * bar_off
        by0 = tv - ca * bar_off
        p1 = (int(round(bx0 - ca * bar_len)), int(round(by0 - sa * bar_len)))
        p2 = (int(round(bx0 + ca * bar_len)), int(round(by0 + sa * bar_len)))
        sh_off = (int(round(-light_vec[0] * 1.5)), int(round(-light_vec[1] * 1.5)))
        cv2.line(
            img,
            (p1[0] + sh_off[0], p1[1] + sh_off[1]),
            (p2[0] + sh_off[0], p2[1] + sh_off[1]),
            _clamp_bgr(lid_base * 0.80),
            max(1, int(round(bar_half_w * 2))),
            cv2.LINE_AA,
        )
        cv2.line(
            img,
            p1,
            p2,
            _clamp_bgr(np.minimum(255.0, lid_base * 1.04)),
            max(1, int(round(bar_half_w * 1.6))),
            cv2.LINE_AA,
        )

    # Two small dark wire holes.
    hole_sep = tr * float(rng.uniform(0.34, 0.52))
    hole_r = max(1, int(round(tr * float(rng.uniform(0.085, 0.125)))))
    h1 = (tu + ca * hole_sep, tv + sa * hole_sep)
    h2 = (tu - ca * hole_sep, tv - sa * hole_sep)
    hole_col = _jitter_bgr(rng, (36, 36, 38), 10.0)
    hole_rim = _clamp_bgr(lid_base * 0.72)
    for hx, hy in (h1, h2):
        ihx, ihy = int(round(hx)), int(round(hy))
        cv2.circle(img, (ihx, ihy), hole_r + 1, hole_rim, 1, cv2.LINE_AA)
        cv2.circle(img, (ihx, ihy), hole_r, hole_col, -1, cv2.LINE_AA)

    return h1, h2


def _make_wire_spec(
    rng: np.random.Generator,
    start: Tuple[float, float],
    color: Tuple[int, int, int],
    base_angle: float,
    tangle: float,
    lid_diam_px: float,
) -> Tuple[np.ndarray, Tuple[int, int, int], int, Tuple[float, float]]:
    angle_spread = 0.35 + 2.75 * tangle
    ang0 = base_angle + float(rng.uniform(-angle_spread, angle_spread))
    length = float(rng.uniform(1.5, 4.0)) * lid_diam_px

    # Bend control points smoothly; higher tangle creates stronger S-bends and curls.
    turn1 = float(rng.uniform(-1.0, 1.0)) * (0.45 + 1.55 * tangle)
    turn2 = float(rng.uniform(-1.0, 1.0)) * (0.65 + 1.95 * tangle)
    s1 = length * float(rng.uniform(0.28, 0.42))
    s2 = length * float(rng.uniform(0.58, 0.74))
    p0 = start
    p1 = (p0[0] + math.cos(ang0) * s1, p0[1] + math.sin(ang0) * s1)
    p2 = (p0[0] + math.cos(ang0 + turn1) * s2, p0[1] + math.sin(ang0 + turn1) * s2)
    p3 = (p0[0] + math.cos(ang0 + turn2) * length, p0[1] + math.sin(ang0 + turn2) * length)
    pts = _bezier_points(p0, p1, p2, p3, n=18)
    thick = max(2, int(round(lid_diam_px * float(rng.uniform(0.06, 0.10)))))
    end_dx = float(pts[-1, 0] - pts[-2, 0])
    end_dy = float(pts[-1, 1] - pts[-2, 1])
    end_len = max(1e-3, math.hypot(end_dx, end_dy))
    return pts, color, thick, (end_dx / end_len, end_dy / end_len)


def _draw_wires(
    img: np.ndarray,
    owner_lid: Optional[np.ndarray],
    owner_empty: Optional[np.ndarray],
    wires: Sequence[Tuple[np.ndarray, Tuple[int, int, int], int, Tuple[float, float]]],
    light_vec: Tuple[float, float],
    rng: np.random.Generator,
    lid_diam_px: float,
) -> None:
    """Render wire drop shadows, rounded wire bodies, highlights, and frayed copper tips."""
    if not wires:
        return
    h, w = img.shape[:2]

    # Single blurred shadow mask keeps shadows soft and fast across 100+ wires.
    sh_scale = 0.5
    sh_mask = np.full((h // 2, w // 2), 255, dtype=np.uint8)
    sh_dx = -light_vec[0] * max(2.0, lid_diam_px * 0.055)
    sh_dy = -light_vec[1] * max(2.0, lid_diam_px * 0.055)
    sh_off = np.array([[sh_dx, sh_dy]], dtype=np.float32)
    for pts, _, thick, _ in wires:
        sp = np.round((pts.astype(np.float32) + sh_off) * sh_scale).astype(np.int32)
        cv2.polylines(sh_mask, [sp], False, 158, max(1, int(round(thick * sh_scale)) + 1), cv2.LINE_AA)
    sh_mask = cv2.GaussianBlur(sh_mask, (0, 0), sigmaX=1.6)
    sh_full = cv2.resize(sh_mask, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)
    img[:] = np.clip(img.astype(np.float32) * sh_full[:, :, None], 0, 255).astype(np.uint8)

    order = rng.permutation(len(wires))
    hi_dx = int(round(light_vec[0] * 1.2))
    hi_dy = int(round(light_vec[1] * 1.2))
    hi_off = np.array([[hi_dx, hi_dy]], dtype=np.int32)

    for idx in order:
        pts, col, thick, (ex, ey) = wires[int(idx)]
        lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
        outline_col = _clamp_bgr((col[0] * 0.62, col[1] * 0.62, col[2] * 0.62)) if lum > 170 else _clamp_bgr(
            (col[0] * 0.45, col[1] * 0.45, col[2] * 0.45)
        )
        hi_col = _clamp_bgr((col[0] + (255 - col[0]) * 0.42, col[1] + (255 - col[1]) * 0.42, col[2] + (255 - col[2]) * 0.42))

        cv2.polylines(img, [pts], False, outline_col, thick + 2, cv2.LINE_AA)
        cv2.polylines(img, [pts], False, col, thick, cv2.LINE_AA)
        hi_thick = max(1, thick // 3)
        cv2.polylines(img, [pts + hi_off], False, hi_col, hi_thick, cv2.LINE_AA)

        # Short frayed copper tip.
        tip_x, tip_y = float(pts[-1, 0]), float(pts[-1, 1])
        base_tip_ang = math.atan2(ey, ex)
        tip_len = lid_diam_px * float(rng.uniform(0.08, 0.20))
        n_strands = int(rng.integers(2, 4))
        for _ in range(n_strands):
            sa = base_tip_ang + float(rng.uniform(-0.48, 0.48))
            sl = tip_len * float(rng.uniform(0.65, 1.15))
            tx = int(round(tip_x + math.cos(sa) * sl))
            ty = int(round(tip_y + math.sin(sa) * sl))
            copper = _jitter_bgr(rng, (48, 118, 196), 18.0)
            cv2.line(img, (int(round(tip_x)), int(round(tip_y))), (tx, ty), copper, 1, cv2.LINE_AA)

        if owner_lid is not None:
            cv2.polylines(owner_lid, [pts], False, 0, thick, cv2.LINE_8)
        if owner_empty is not None:
            cv2.polylines(owner_empty, [pts], False, 0, thick, cv2.LINE_8)


def _draw_occluder(
    img: np.ndarray,
    owner_lid: np.ndarray,
    owner_empty: np.ndarray,
    rng: np.random.Generator,
    proj,
    L: float,
    W_box: float,
    rim_h: float,
    lid_diam_px: float,
    cardboard_bgr: np.ndarray,
    mottle: np.ndarray,
    axis_u: float,
    axis_v: float,
    light_vec: Tuple[float, float],
) -> None:
    """Cover part of the box with a folded flap, hand-coloured blob, or wire bunch."""
    h, w = img.shape[:2]
    choice = str(rng.choice(("flap", "hand", "wires"), p=(0.35, 0.35, 0.30)))

    if choice == "flap":
        # Fold one flap inward over the lids.
        edge = int(rng.integers(0, 4))
        depth = float(rng.uniform(0.18, 0.45))
        if edge == 0:
            pts_l = [(-L / 2, -W_box / 2), (L / 2, -W_box / 2), (L / 2 * 0.9, -W_box / 2 + W_box * depth), (-L / 2 * 0.9, -W_box / 2 + W_box * depth)]
        elif edge == 2:
            pts_l = [(-L / 2, W_box / 2), (L / 2, W_box / 2), (L / 2 * 0.9, W_box / 2 - W_box * depth), (-L / 2 * 0.9, W_box / 2 - W_box * depth)]
        elif edge == 1:
            pts_l = [(L / 2, -W_box / 2), (L / 2, W_box / 2), (L / 2 - L * depth * 0.65, W_box / 2 * 0.92), (L / 2 - L * depth * 0.65, -W_box / 2 * 0.92)]
        else:
            pts_l = [(-L / 2, -W_box / 2), (-L / 2, W_box / 2), (-L / 2 + L * depth * 0.65, W_box / 2 * 0.92), (-L / 2 + L * depth * 0.65, -W_box / 2 * 0.92)]
        poly = np.round([proj(x, y, rim_h + 0.35)[:2] for x, y in pts_l]).astype(np.int32)
        shade = float(rng.uniform(0.75, 1.15))
        # Soft drop shadow under folded flap.
        sh = img.copy()
        off = np.array([[int(round(-light_vec[0] * 10)), int(round(-light_vec[1] * 10))]], dtype=np.int32)
        cv2.fillConvexPoly(sh, poly + off, (20, 18, 16))
        cv2.addWeighted(sh, 0.32, img, 0.68, 0.0, img)
        _fill_cardboard_poly(
            img,
            poly,
            cardboard_bgr,
            axis_u,
            axis_v,
            float(rng.uniform(0.7, 1.2)),
            float(rng.uniform(2.5, 6.0)),
            mottle,
            light_vec,
            shade=shade,
            edge_bgr=_clamp_bgr(cardboard_bgr * 0.45),
            edge_thick=2,
        )
        cv2.fillConvexPoly(owner_lid, poly, 0, cv2.LINE_8)
        cv2.fillConvexPoly(owner_empty, poly, 0, cv2.LINE_8)

    elif choice == "hand":
        # Skin-toned palm + fingers reaching onto a random region inside the box.
        tx, ty = proj(float(rng.uniform(-0.38 * L, 0.38 * L)), float(rng.uniform(-0.32 * W_box, 0.32 * W_box)), rim_h)[:2]
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -dy, dx

        # Varied skin tones (BGR).
        skin_palettes = np.array(
            [[106, 138, 188], [88, 118, 164], [134, 168, 214], [72, 98, 138], [156, 186, 224]],
            dtype=np.float32,
        )
        skin = rng.choice(skin_palettes) + rng.uniform(-10, 10, size=3).astype(np.float32)
        skin_col = _clamp_bgr(skin)
        skin_dark = _clamp_bgr(skin * 0.78)

        hand_mask = np.zeros((h, w), dtype=np.uint8)
        palm_r = max(24, int(round(lid_diam_px * float(rng.uniform(0.9, 1.35)))))
        palm_cx = int(round(tx + dx * palm_r * 1.15))
        palm_cy = int(round(ty + dy * palm_r * 1.15))
        arm_x = int(round(palm_cx + dx * max(w, h) * 0.35))
        arm_y = int(round(palm_cy + dy * max(w, h) * 0.35))
        cv2.line(hand_mask, (palm_cx, palm_cy), (arm_x, arm_y), 255, int(round(palm_r * 1.55)), cv2.LINE_AA)
        cv2.circle(hand_mask, (palm_cx, palm_cy), palm_r, 255, -1, cv2.LINE_AA)
        for fi in range(-2, 2):
            f_lat = (fi + 0.5) * palm_r * 0.42
            f_len = palm_r * float(rng.uniform(1.15, 1.55))
            f0 = (int(round(palm_cx + px * f_lat)), int(round(palm_cy + py * f_lat)))
            f1 = (int(round(f0[0] - dx * f_len)), int(round(f0[1] - dy * f_len)))
            cv2.line(hand_mask, f0, f1, 255, max(10, int(round(palm_r * 0.32))), cv2.LINE_AA)

        # Soft shadow beneath the hand.
        sh_off_x = int(round(-light_vec[0] * 12))
        sh_off_y = int(round(-light_vec[1] * 12))
        sh_small = cv2.resize(hand_mask, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        mat = np.float32([[1, 0, sh_off_x * 0.25], [0, 1, sh_off_y * 0.25]])
        sh_small = cv2.warpAffine(sh_small, mat, (w // 4, h // 4))
        sh_small = cv2.GaussianBlur(sh_small, (0, 0), sigmaX=2.8)
        sh_alpha = (cv2.resize(sh_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0) * 0.42
        img[:] = np.clip(img.astype(np.float32) * (1.0 - sh_alpha[:, :, None]), 0, 255).astype(np.uint8)

        # Draw shaded skin region.
        sel = hand_mask > 127
        if np.any(sel):
            img[sel] = skin_col
            inner = cv2.erode(hand_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
            edge = (hand_mask > 127) & (inner == 0)
            img[edge] = skin_dark
            owner_lid[sel] = 0
            owner_empty[sel] = 0

    else:
        # Dense bunch of tangled wires dropped over part of the box.
        cx_l = float(rng.uniform(-0.35 * L, 0.35 * L))
        cy_l = float(rng.uniform(-0.28 * W_box, 0.28 * W_box))
        cx, cy = proj(cx_l, cy_l, rim_h)[:2]
        pair = WIRE_PAIRS[int(rng.integers(0, len(WIRE_PAIRS)))]
        n_bunch = int(rng.integers(12, 24))
        bunch_wires = []
        for k in range(n_bunch):
            ox = cx + float(rng.uniform(-0.8, 0.8)) * lid_diam_px
            oy = cy + float(rng.uniform(-0.8, 0.8)) * lid_diam_px
            col = _jitter_bgr(rng, pair[k % 2], 14.0)
            bunch_wires.append(_make_wire_spec(rng, (ox, oy), col, float(rng.uniform(0, 2 * math.pi)), 0.95, lid_diam_px))
        _draw_wires(img, owner_lid, owner_empty, bunch_wires, light_vec, rng, lid_diam_px)


def _draw_negative_scene(img: np.ndarray, rng: np.random.Generator, light_vec: Tuple[float, float]) -> None:
    """Draw hard-negative scenes containing no open box."""
    h, w = img.shape[:2]
    long_side = max(w, h)
    modes = []
    choice = str(rng.choice(("closed_box", "lying_caps", "paper_and_cups", "mixed"), p=(0.28, 0.32, 0.22, 0.18)))
    if choice == "mixed":
        modes = ["lying_caps", "paper_and_cups"]
        if rng.random() < 0.5:
            modes.append("closed_box")
    else:
        modes = [choice]

    if "closed_box" in modes:
        bw = float(rng.uniform(0.32, 0.68)) * long_side
        bh = bw * float(rng.uniform(0.50, 0.72))
        cx = float(rng.uniform(0.28, 0.72)) * w
        cy = float(rng.uniform(0.28, 0.72)) * h
        ang = float(rng.uniform(-25, 25)) if rng.random() < 0.7 else float(rng.uniform(0, 360))
        rect = ((cx, cy), (bw, bh), ang)
        pts = np.round(cv2.boxPoints(rect)).astype(np.int32)
        # Drop shadow.
        sh = img.copy()
        off = np.array([[int(round(-light_vec[0] * 14)), int(round(-light_vec[1] * 14))]], dtype=np.int32)
        cv2.fillConvexPoly(sh, pts + off, (20, 20, 20))
        cv2.addWeighted(sh, 0.35, img, 0.65, 0.0, img)

        white_box = _jitter_bgr(rng, (232, 234, 236), 10.0)
        cv2.fillConvexPoly(img, pts, white_box, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (150, 152, 155), 2, cv2.LINE_AA)

        # Red and purple print bands rotated along box axis.
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        vx, vy = -uy, ux
        red_col = _jitter_bgr(rng, (45, 42, 198), 16.0)
        purple_col = _jitter_bgr(rng, (148, 48, 128), 16.0)
        for frac, band_h, col in ((-0.26, 0.14, purple_col), (0.04, 0.11, red_col), (0.28, 0.07, purple_col)):
            bx = cx + vx * bh * frac
            by = cy + vy * bh * frac
            brect = ((bx, by), (bw * 0.90, bh * band_h), ang)
            cv2.fillConvexPoly(img, np.round(cv2.boxPoints(brect)).astype(np.int32), col, cv2.LINE_AA)
        # Faint white print bars simulating logo / text.
        for j in range(3):
            ox = cx + ux * (j - 1) * bw * 0.24 - vx * bh * 0.26
            oy = cy + uy * (j - 1) * bw * 0.24 - vy * bh * 0.26
            trect = ((ox, oy), (bw * 0.16, bh * 0.05), ang)
            cv2.fillConvexPoly(img, np.round(cv2.boxPoints(trect)).astype(np.int32), (235, 235, 238), cv2.LINE_AA)

    if "paper_and_cups" in modes:
        # Sheets of paper with faint text lines.
        for _ in range(int(rng.integers(1, 3))):
            pw = float(rng.uniform(0.18, 0.40)) * long_side
            ph = pw * float(rng.uniform(0.65, 1.45))
            px = float(rng.uniform(0.18, 0.82)) * w
            py = float(rng.uniform(0.18, 0.82)) * h
            ang = float(rng.uniform(0, 180))
            pts = np.round(cv2.boxPoints(((px, py), (pw, ph), ang))).astype(np.int32)
            sh = img.copy()
            cv2.fillConvexPoly(sh, pts + np.array([[6, 6]], dtype=np.int32), (25, 25, 25))
            cv2.addWeighted(sh, 0.25, img, 0.75, 0.0, img)
            cv2.fillConvexPoly(img, pts, _jitter_bgr(rng, (238, 240, 242), 8.0), cv2.LINE_AA)
            rad = math.radians(ang)
            ux, uy = math.cos(rad), math.sin(rad)
            vx, vy = -uy, ux
            for row in range(-4, 5):
                lx = px + vx * row * (ph * 0.085)
                ly = py + vy * row * (ph * 0.085)
                half = pw * float(rng.uniform(0.25, 0.40))
                p0 = (int(round(lx - ux * half)), int(round(ly - uy * half)))
                p1 = (int(round(lx + ux * half)), int(round(ly + uy * half)))
                cv2.line(img, p0, p1, (150, 152, 158), 2, cv2.LINE_AA)

        # Round white objects (cup from above, tape roll, bottle cap/bowl).
        for _ in range(int(rng.integers(1, 4))):
            r = int(rng.uniform(32, 95))
            cx = int(rng.uniform(r, max(r + 1, w - r)))
            cy = int(rng.uniform(r, max(r + 1, h - r)))
            cv2.circle(img, (cx + 6, cy + 7), r + 2, (28, 28, 28), -1, cv2.LINE_AA)
            obj_type = int(rng.integers(0, 3))
            outer = _jitter_bgr(rng, (236, 238, 240), 10.0)
            cv2.circle(img, (cx, cy), r, outer, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, (165, 168, 172), 2, cv2.LINE_AA)
            if obj_type == 0:
                # Cup seen from above with coffee/empty dark inside.
                inside_col = _jitter_bgr(rng, (48, 66, 92), 20.0) if rng.random() < 0.6 else _jitter_bgr(rng, (185, 188, 192), 15.0)
                cv2.circle(img, (cx, cy), int(r * 0.84), inside_col, -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), int(r * 0.84), (210, 212, 216), 2, cv2.LINE_AA)
            elif obj_type == 1:
                # Tape roll with brown cardboard core.
                cv2.circle(img, (cx, cy), int(r * 0.56), (62, 94, 134), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), int(r * 0.44), (35, 35, 38), -1, cv2.LINE_AA)
            else:
                # Plastic lid / bowl.
                cv2.circle(img, (cx, cy), int(r * 0.72), _clamp_bgr((outer[0] - 18, outer[1] - 18, outer[2] - 18)), 2, cv2.LINE_AA)

    if "lying_caps" in modes:
        # White cylindrical capacitors lying on their side with rounded ends, print lines, and wires.
        n_caps = int(rng.integers(1, 5))
        wires = []
        cap_w_ref = float(rng.uniform(48, 110))
        for _ in range(n_caps):
            diam = cap_w_ref * float(rng.uniform(0.85, 1.15))
            length = diam * float(rng.uniform(1.85, 2.35))
            cx = float(rng.uniform(0.16, 0.84)) * w
            cy = float(rng.uniform(0.16, 0.84)) * h
            ang = float(rng.uniform(0, 360))
            rad = math.radians(ang)
            ux, uy = math.cos(rad), math.sin(rad)
            vx, vy = -uy, ux

            p0 = (cx - ux * (length * 0.5 - diam * 0.5), cy - uy * (length * 0.5 - diam * 0.5))
            p1 = (cx + ux * (length * 0.5 - diam * 0.5), cy + uy * (length * 0.5 - diam * 0.5))
            # Shadow.
            cv2.line(
                img,
                (int(round(p0[0] + 6)), int(round(p0[1] + 7))),
                (int(round(p1[0] + 6)), int(round(p1[1] + 7))),
                (28, 28, 28),
                int(round(diam * 1.04)),
                cv2.LINE_AA,
            )
            # Rounded cylinder body.
            body_col = _jitter_bgr(rng, (232, 234, 236), 10.0)
            cv2.line(
                img,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                _clamp_bgr((body_col[0] * 0.72, body_col[1] * 0.72, body_col[2] * 0.72)),
                int(round(diam)) + 2,
                cv2.LINE_AA,
            )
            cv2.line(
                img,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                body_col,
                int(round(diam)),
                cv2.LINE_AA,
            )
            # Subtle specular highlight along top edge.
            cv2.line(
                img,
                (int(round(p0[0] + vx * diam * 0.16)), int(round(p0[1] + vy * diam * 0.16))),
                (int(round(p1[0] + vx * diam * 0.16)), int(round(p1[1] + vy * diam * 0.16))),
                (250, 250, 252),
                max(2, int(round(diam * 0.16))),
                cv2.LINE_AA,
            )
            # Faint grey/blue print lines.
            for row in range(-1, 2):
                lp0 = (
                    int(round(cx - ux * length * 0.28 + vx * row * diam * 0.18)),
                    int(round(cy - uy * length * 0.28 + vy * row * diam * 0.18)),
                )
                lp1 = (
                    int(round(cx + ux * length * 0.24 + vx * row * diam * 0.18)),
                    int(round(cy + uy * length * 0.24 + vy * row * diam * 0.18)),
                )
                cv2.line(img, lp0, lp1, (118, 122, 134), max(1, int(round(diam * 0.05))), cv2.LINE_AA)

            # Two wires exiting one end.
            pair = WIRE_PAIRS[int(rng.integers(0, len(WIRE_PAIRS)))]
            end_x = cx + ux * length * 0.48
            end_y = cy + uy * length * 0.48
            for k, side_s in enumerate((-0.18, 0.18)):
                start = (end_x + vx * diam * side_s, end_y + vy * diam * side_s)
                col = _jitter_bgr(rng, pair[k], 10.0)
                wires.append(_make_wire_spec(rng, start, col, rad, 0.55, diam))
        _draw_wires(img, None, None, wires, light_vec, rng, cap_w_ref)


def _apply_camera_effects(
    img: np.ndarray,
    rng: np.random.Generator,
    light_vec: Tuple[float, float],
    lid_centers: Sequence[Tuple[float, float, float]],
) -> np.ndarray:
    """Apply lighting temperature, brightness, gradient, person shadow, glare, blur, noise, JPEG."""
    h, w = img.shape[:2]
    work = img.astype(np.float32)

    # Warm or cold lighting tint (BGR gains).
    temp = str(rng.choice(("warm", "neutral", "cold"), p=(0.35, 0.35, 0.30)))
    if temp == "warm":
        gains = np.array([rng.uniform(0.86, 0.96), rng.uniform(0.96, 1.02), rng.uniform(1.04, 1.14)], dtype=np.float32)
    elif temp == "cold":
        gains = np.array([rng.uniform(1.04, 1.14), rng.uniform(0.98, 1.04), rng.uniform(0.86, 0.96)], dtype=np.float32)
    else:
        gains = rng.uniform(0.95, 1.05, size=3).astype(np.float32)

    brightness = float(rng.uniform(0.45, 1.25))
    work *= (gains * brightness)[None, None, :]

    # One-sided light gradient.
    grad_strength = float(rng.uniform(0.06, 0.24))
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    ramp = 1.0 + grad_strength * (xs * light_vec[0] + ys * light_vec[1])
    work *= ramp[:, :, None]

    # Soft shadow of a person leaning over the box (~32%).
    if rng.random() < 0.32:
        sh = np.ones((h // 8, w // 8), dtype=np.float32)
        scx = int(rng.uniform(0.1, 0.9) * (w // 8))
        scy = int(rng.uniform(0.1, 0.9) * (h // 8))
        sax = int(rng.uniform(0.18, 0.45) * (w // 8))
        say = int(rng.uniform(0.18, 0.45) * (h // 8))
        cv2.ellipse(sh, (scx, scy), (sax, say), float(rng.uniform(0, 180)), 0, 360, float(rng.uniform(0.55, 0.80)), -1)
        sh = cv2.GaussianBlur(sh, (0, 0), sigmaX=float(rng.uniform(4.0, 9.0)))
        sh_full = cv2.resize(sh, (w, h), interpolation=cv2.INTER_LINEAR)
        work *= sh_full[:, :, None]

    # Glare spots on lids (~42%).
    if lid_centers and rng.random() < 0.42:
        n_glare = int(rng.integers(1, min(6, len(lid_centers) + 1)))
        idxs = rng.choice(len(lid_centers), size=n_glare, replace=False)
        for idx in idxs:
            gx, gy, gr = lid_centers[int(idx)]
            bounds = _roi_bounds(gx - gr * 1.4, gy - gr * 1.4, gx + gr * 1.4, gy + gr * 1.4, w, h)
            if bounds is None:
                continue
            x0, y0, x1, y1 = bounds
            gxs = np.arange(x0, x1, dtype=np.float32)[None, :]
            gys = np.arange(y0, y1, dtype=np.float32)[:, None]
            ox = gx + float(rng.uniform(-0.25, 0.25)) * gr
            oy = gy + float(rng.uniform(-0.25, 0.25)) * gr
            sig = max(2.0, gr * float(rng.uniform(0.28, 0.55)))
            spot = np.exp(-((gxs - ox) ** 2 + (gys - oy) ** 2) / (2.0 * sig * sig)) * float(rng.uniform(28.0, 75.0))
            work[y0:y1, x0:x1] += spot[:, :, None]

    # Sensor noise (slightly stronger in darker scenes).
    noise_std = float(rng.uniform(1.0, 7.5)) * (1.25 if brightness < 0.7 else 1.0)
    work += rng.standard_normal(work.shape, dtype=np.float32) * np.float32(noise_std)
    out = np.clip(work, 0, 255).astype(np.uint8)

    # Defocus blur (sigma 0 to 1.6).
    sigma = float(rng.uniform(0.0, 1.6))
    if sigma >= 0.2:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Motion blur (0 to 6 px).
    motion = float(rng.uniform(0.0, 6.0))
    if motion >= 1.5:
        ksize = max(3, int(round(motion)) | 1)
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        c = ksize // 2
        ma = float(rng.uniform(0.0, math.pi))
        dx = 0.5 * motion * math.cos(ma)
        dy = 0.5 * motion * math.sin(ma)
        cv2.line(
            kernel,
            (int(round(c - dx)), int(round(c - dy))),
            (int(round(c + dx)), int(round(c + dy))),
            1.0,
            1,
        )
        ksum = float(kernel.sum())
        if ksum > 0.0:
            kernel /= ksum
            out = cv2.filter2D(out, -1, kernel)

    # JPEG compression artifacts (quality 45 to 95).
    quality = int(rng.integers(45, 96))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if decoded is not None:
            out = decoded

    return out


def _choose_missing_slots(rng: np.random.Generator) -> set[Tuple[int, int]]:
    n_missing = int(rng.integers(1, 11))
    all_slots = [(r, c) for r in range(ROWS) for c in range(COLS)]
    corners = [(0, 0), (0, COLS - 1), (ROWS - 1, 0), (ROWS - 1, COLS - 1)]
    edges = [s for s in all_slots if s[0] in (0, ROWS - 1) or s[1] in (0, COLS - 1)]

    missing: set[Tuple[int, int]] = set()
    mode = str(rng.choice(("cluster", "edge", "mixed", "random"), p=(0.30, 0.25, 0.25, 0.20)))

    if mode in ("edge", "mixed"):
        pool = corners if rng.random() < 0.5 else edges
        missing.add(pool[int(rng.integers(0, len(pool)))])

    if mode in ("cluster", "mixed") and len(missing) < n_missing:
        seed = next(iter(missing)) if missing else all_slots[int(rng.integers(0, len(all_slots)))]
        missing.add(seed)
        frontier = [seed]
        while len(missing) < n_missing and frontier:
            r, c = frontier[int(rng.integers(0, len(frontier)))]
            nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < ROWS and 0 <= c + dc < COLS]
            candidates = [p for p in nbrs if p not in missing]
            if not candidates:
                frontier.remove((r, c))
                continue
            pick = candidates[int(rng.integers(0, len(candidates)))]
            missing.add(pick)
            frontier.append(pick)

    while len(missing) < n_missing:
        missing.add(all_slots[int(rng.integers(0, len(all_slots)))])
    return missing


def _draw_box_once(
    rng: np.random.Generator, kind: str, occlude: Optional[bool]
) -> Tuple[np.ndarray, List[Label]]:
    w, h = ASPECT_CHOICES[int(rng.choice(len(ASPECT_CHOICES), p=ASPECT_PROBS))]
    long_side = max(w, h)
    img, _ = _make_background(rng, w, h)

    light_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    light_vec = (math.cos(light_ang), math.sin(light_ang))

    if kind == "negative":
        _draw_negative_scene(img, rng, light_vec)
        out = _apply_camera_effects(img, rng, light_vec, ())
        return out, []

    # 10x5 grid geometry in capacitor-diameter units (D = 1.0, lid radius = 0.5).
    pitch_x = float(rng.uniform(1.00, 1.08))
    pitch_y = float(rng.uniform(1.00, 1.08))
    margin_x = float(rng.uniform(0.10, 0.36))
    margin_y = float(rng.uniform(0.10, 0.36))
    L = (ROWS - 1) * pitch_x + 1.0 + 2.0 * margin_x
    W_box = (COLS - 1) * pitch_y + 1.0 + 2.0 * margin_y
    cap_h = float(rng.uniform(1.70, 2.20))
    rim_h = cap_h * float(rng.uniform(0.95, 1.18))

    # Rotation: 25% any angle, else within 8 degrees of straight along the long side.
    if rng.random() < 0.25:
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
    else:
        base_deg = 0.0 if w >= h else 90.0
        if rng.random() < 0.5:
            base_deg += 180.0
        theta = math.radians(base_deg + float(rng.uniform(-8.0, 8.0)))
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    # Box length 45% to 105% of long side; keep rotated full boxes reasonably framed.
    box_len_px = float(rng.uniform(0.45, 1.05)) * long_side
    rot_w_ratio = abs(cos_t) + (W_box / L) * abs(sin_t)
    rot_h_ratio = abs(sin_t) + (W_box / L) * abs(cos_t)
    fit_len = min(w / max(0.2, rot_w_ratio), h / max(0.2, rot_h_ratio))
    if kind == "full":
        box_len_px = min(box_len_px, fit_len * 1.04)
    elif box_len_px > fit_len * 1.25:
        box_len_px = float(rng.uniform(0.55, 1.12)) * fit_len

    # Camera height above lids: 28..75 cm with 28 mm diameter => 10..27 diameters.
    cam_height_lid = float(rng.uniform(10.0, 27.0))
    cam_z = cam_height_lid + cap_h
    focal = (box_len_px / L) * cam_height_lid
    lid_diam_px = box_len_px / L

    # Optical centre near image centre; shift box centre within available slack.
    cam_cx = w * 0.5 + float(rng.uniform(-0.10, 0.10)) * w
    cam_cy = h * 0.5 + float(rng.uniform(-0.10, 0.10)) * h

    proj_w = box_len_px * rot_w_ratio
    proj_h = box_len_px * rot_h_ratio
    if kind == "full":
        slack_x = max(0.03 * w, min(0.14 * w, 0.42 * max(0.0, w - proj_w)))
        slack_y = max(0.03 * h, min(0.14 * h, 0.42 * max(0.0, h - proj_h)))
    else:
        slack_x = 0.14 * w
        slack_y = 0.14 * h
    box_cx_px = w * 0.5 + float(rng.uniform(-slack_x, slack_x))
    box_cy_px = h * 0.5 + float(rng.uniform(-slack_y, slack_y))

    cam_wx = -(box_cx_px - cam_cx) * cam_height_lid / focal
    cam_wy = -(box_cy_px - cam_cy) * cam_height_lid / focal

    def proj(lx: float, ly: float, z: float) -> Tuple[float, float, float, float]:
        wx = lx * cos_t - ly * sin_t
        wy = lx * sin_t + ly * cos_t
        dz = cam_z - z
        scale = focal / dz
        u = cam_cx + (wx - cam_wx) * scale
        v = cam_cy + (wy - cam_wy) * scale
        dist_sq = (wx - cam_wx) ** 2 + (wy - cam_wy) ** 2
        return u, v, 0.5 * scale, dist_sq

    cardboard_bgr = _make_cardboard_color(rng)
    mottle = _lowfreq_noise(rng, w, h, 24, 10.0) + _lowfreq_noise(rng, w, h, 5, 4.0)
    # Corrugation lines aligned with box length axis.
    _draw_open_box(
        img,
        rng,
        proj,
        L,
        W_box,
        rim_h,
        cardboard_bgr,
        mottle,
        cos_t,
        sin_t,
        light_vec,
        cos_t,
        sin_t,
    )

    if kind == "empty":
        out = _apply_camera_effects(img, rng, light_vec, ())
        return out, []

    # Build slot centres with slow row bend + per-capacitor jitter (up to 0.08 D).
    bow_amp_x = float(rng.uniform(-0.12, 0.12))
    bow_amp_y = float(rng.uniform(-0.14, 0.14))
    bow_phase = float(rng.uniform(0.0, math.pi))

    entries: List[Tuple[int, str, float, float]] = []  # (slot_id, type, lx, ly)
    if kind in ("full", "missing"):
        missing = _choose_missing_slots(rng) if kind == "missing" else set()
        for r in range(ROWS):
            u_norm = (r / (ROWS - 1)) * 2.0 - 1.0
            for c in range(COLS):
                v_norm = (c / (COLS - 1)) * 2.0 - 1.0
                lx = (r - (ROWS - 1) * 0.5) * pitch_x + bow_amp_x * math.sin(v_norm * math.pi * 0.5) + float(rng.uniform(-0.08, 0.08))
                ly = (c - (COLS - 1) * 0.5) * pitch_y + bow_amp_y * math.sin(u_norm * math.pi + bow_phase) + float(rng.uniform(-0.08, 0.08))
                slot_id = r * COLS + c + 1
                entries.append((slot_id, "empty_slot" if (r, c) in missing else "lid", lx, ly))
    else:  # sparse: 1 to 8 standing capacitors, NO empty_slot labels
        n_sparse = int(rng.integers(1, 9))
        placed: List[Tuple[float, float]] = []
        if rng.random() < 0.45:
            # Placed on random grid slots.
            all_rc = [(r, c) for r in range(ROWS) for c in range(COLS)]
            chosen = rng.choice(len(all_rc), size=n_sparse, replace=False)
            for idx in chosen:
                r, c = all_rc[int(idx)]
                lx = (r - (ROWS - 1) * 0.5) * pitch_x + float(rng.uniform(-0.08, 0.08))
                ly = (c - (COLS - 1) * 0.5) * pitch_y + float(rng.uniform(-0.08, 0.08))
                placed.append((lx, ly))
        else:
            # Placed freely inside the box floor without overlapping.
            for _ in range(n_sparse * 25):
                if len(placed) >= n_sparse:
                    break
                lx = float(rng.uniform(-L * 0.5 + 0.58, L * 0.5 - 0.58))
                ly = float(rng.uniform(-W_box * 0.5 + 0.58, W_box * 0.5 - 0.58))
                if all(math.hypot(lx - px, ly - py) >= 1.04 for px, py in placed):
                    placed.append((lx, ly))
        for k, (lx, ly) in enumerate(placed):
            entries.append((k + 1, "lid", lx, ly))

    # Project base and lid positions for every entry.
    owner_lid = np.zeros((h, w), dtype=np.uint8)
    owner_empty = np.zeros((h, w), dtype=np.uint8)
    meta: Dict[int, Tuple[str, float, float, float]] = {}

    floor_bgr = cardboard_bgr * 0.65
    projected = []
    for slot_id, role, lx, ly in entries:
        bu, bv, br, dist_sq = proj(lx, ly, 0.0)
        tu, tv, tr, _ = proj(lx, ly, cap_h)
        projected.append((dist_sq, slot_id, role, bu, bv, br, tu, tv, tr))
        meta[slot_id] = (role, tu, tv, tr)

    # First draw empty-slot shadows and stamp their missing-lid circles into owner_empty.
    for _, slot_id, role, bu, bv, br, tu, tv, tr in projected:
        if role == "empty_slot":
            _draw_empty_slot(img, bu, bv, br, floor_bgr)
            cv2.circle(owner_empty, (int(round(tu)), int(round(tv))), max(2, int(round(tr))), int(slot_id), -1, cv2.LINE_8)

    # Draw capacitors farthest from camera nadir FIRST so nearer ones overlap them naturally.
    projected.sort(key=lambda item: -item[0])

    # Shared plastic tone per box with slight per-can variation.
    box_side_tone = float(rng.uniform(194, 230))
    box_side_tint = rng.uniform(-7, 7, size=3).astype(np.float32)
    pair = WIRE_PAIRS[int(rng.integers(0, len(WIRE_PAIRS)))]
    tangle = float(rng.uniform(0.05, 1.0))
    shared_dir = float(rng.uniform(0.0, 2.0 * math.pi))

    wires: List[Tuple[np.ndarray, Tuple[int, int, int], int, Tuple[float, float]]] = []
    lid_centers: List[Tuple[float, float, float]] = []

    for _, slot_id, role, bu, bv, br, tu, tv, tr in projected:
        if role != "lid":
            continue
        side_base = np.clip(box_side_tone + box_side_tint + rng.uniform(-7, 7, size=3).astype(np.float32), 178, 240)
        lid_delta = float(rng.uniform(-16, 22))
        h1, h2 = _draw_capacitor(
            img,
            owner_lid,
            owner_empty,
            slot_id,
            bu,
            bv,
            br,
            tu,
            tv,
            tr,
            side_base,
            lid_delta,
            light_vec,
            rng,
        )
        lid_centers.append((tu, tv, tr))
        # Each capacitor has 2 wires starting in its holes.
        for k, hole_pt in enumerate((h1, h2)):
            wcol = _jitter_bgr(rng, pair[k], 14.0)
            base_ang = shared_dir if tangle < 0.45 else float(rng.uniform(0.0, 2.0 * math.pi))
            wires.append(_make_wire_spec(rng, hole_pt, wcol, base_ang, tangle, tr * 2.0))

    _draw_wires(img, owner_lid, owner_empty, wires, light_vec, rng, lid_diam_px)

    do_occlude = (rng.random() < 0.20) if occlude is None else bool(occlude)
    if kind in ("full", "missing") and do_occlude:
        _draw_occluder(
            img,
            owner_lid,
            owner_empty,
            rng,
            proj,
            L,
            W_box,
            rim_h,
            lid_diam_px,
            cardboard_bgr,
            mottle,
            cos_t,
            sin_t,
            light_vec,
        )

    # Measure exact visible fraction of every lid and empty slot from the ID buffers.
    lid_vis = np.bincount(owner_lid.ravel(), minlength=ROWS * COLS + 1)
    empty_vis = np.bincount(owner_empty.ravel(), minlength=ROWS * COLS + 1)

    labels: List[Label] = []
    for slot_id, (role, tu, tv, tr) in meta.items():
        box, inside_area, total_area = _clip_box_and_inside_area(tu, tv, tr, w, h)
        if box is None or total_area <= 0.0:
            continue
        # Drop if more than 30% of the lid circle lies outside the picture.
        if inside_area / total_area < 0.70:
            continue
        if role == "lid":
            if float(lid_vis[slot_id]) / total_area >= 0.40:
                labels.append(("lid", box[0], box[1], box[2], box[3]))
        else:
            if float(empty_vis[slot_id]) / total_area >= 0.50:
                labels.append(("empty_slot", box[0], box[1], box[2], box[3]))

    out = _apply_camera_effects(img, rng, light_vec, lid_centers)
    return out, labels


def draw_box(
    rng: np.random.Generator,
    kind: Optional[str] = None,
    *,
    occlude: Optional[bool] = None,
) -> Tuple[np.ndarray, List[Label]]:
    """Draw one synthetic box image and return (BGR uint8 image, [(class_name, cx, cy, w, h), ...])."""
    if kind is None:
        chosen = str(rng.choice(KINDS, p=KIND_PROBS))
    else:
        chosen = kind
        if chosen not in KINDS:
            raise ValueError(f"Unknown kind {chosen!r}; expected one of {KINDS}")

    # Retry rare draws where occlusion/cropping leaves a 'missing' box without any visible empty_slot.
    max_attempts = 6 if chosen in ("missing", "sparse") else 1
    img = None
    labels: List[Label] = []
    for _ in range(max_attempts):
        img, labels = _draw_box_once(rng, chosen, occlude)
        if chosen == "missing" and not any(lbl[0] == "empty_slot" for lbl in labels):
            continue
        if chosen == "sparse" and not labels:
            continue
        break
    assert img is not None
    return img, labels


def _labels_to_yolo(labels: Sequence[Label], w: int, h: int) -> str:
    lines: List[str] = []
    for cls_name, cx, cy, bw, bh in labels:
        cid = CLASS_TO_ID[cls_name]
        cx_n = min(1.0, max(0.0, cx / w))
        cy_n = min(1.0, max(0.0, cy / h))
        bw_n = min(1.0, max(0.0, bw / w))
        bh_n = min(1.0, max(0.0, bh / h))
        lines.append(f"{cid} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def _is_under_dir(candidate: Path, base: Path) -> bool:
    try:
        candidate.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _clean_managed_files(output_dir: Path) -> None:
    """Remove only files previously written by this script, leaving unrelated files intact."""
    resolved_out = output_dir.resolve()
    summary_path = output_dir / SUMMARY_NAME
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
        if isinstance(summary, dict) and summary.get("script") == "draw_boxes.py":
            for rel in summary.get("files", []):
                target = output_dir / str(rel)
                if _is_under_dir(target, resolved_out) and (target.is_file() or target.is_symlink()):
                    target.unlink()
            summary_path.unlink(missing_ok=True)

    # Also clear any leftover drawn_* files matching this script's exact naming pattern.
    for split in ("train", "val"):
        img_dir = output_dir / "images" / split
        if img_dir.is_dir():
            for path in img_dir.iterdir():
                if path.is_file() and _DRAWN_IMG_RE.match(path.name):
                    path.unlink()
        lbl_dir = output_dir / "labels" / split
        if lbl_dir.is_dir():
            for path in lbl_dir.iterdir():
                if path.is_file() and _DRAWN_LBL_RE.match(path.name):
                    path.unlink()

    # Remove empty managed directories only.
    for rel_dir in ("images/train", "images/val", "labels/train", "labels/val", "images", "labels"):
        d = output_dir / rel_dir
        if d.is_dir():
            try:
                d.rmdir()
            except OSError:
                pass


def _write_data_yaml(output_dir: Path) -> Path:
    data_yaml = output_dir / "data.yaml"
    abs_path = json.dumps(str(output_dir.resolve()), ensure_ascii=False)
    lines = [
        f"path: {abs_path}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for i, name in enumerate(CLASSES):
        lines.append(f"  {i}: {name}")
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_yaml


def _generate_one(task: Tuple[int, int, str, str]) -> Tuple[str, str, int, int]:
    seed, index, split, out_str = task
    cv2.setNumThreads(1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    img, labels = draw_box(rng)
    h, w = img.shape[:2]

    stem = f"drawn_{index:05d}"
    out_dir = Path(out_str)
    img_rel = f"images/{split}/{stem}.jpg"
    lbl_rel = f"labels/{split}/{stem}.txt"

    # High-quality save so the compression level chosen inside draw_box is preserved.
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"Failed to encode image {stem}")
    (out_dir / img_rel).write_bytes(buf.tobytes())
    (out_dir / lbl_rel).write_text(_labels_to_yolo(labels, w, h), encoding="utf-8")

    n_lid = sum(1 for lbl in labels if lbl[0] == "lid")
    n_empty = len(labels) - n_lid
    return img_rel, lbl_rel, n_lid, n_empty


def run(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output)
    if args.count <= 0:
        raise ValueError("--count must be positive.")
    if not (0.0 <= args.val < 1.0):
        raise ValueError("--val must be in [0, 1).")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Pass --overwrite to replace files made by this script."
        )

    if output_dir.exists() and args.overwrite:
        _clean_managed_files(output_dir)

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Deterministic train/val split independent of per-image RNG.
    split_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0x5A17]))
    indices = list(range(args.count))
    split_rng.shuffle(indices)
    if args.val > 0.0 and args.count >= 2:
        n_val = min(args.count - 1, max(1, round(args.count * args.val)))
    else:
        n_val = 0
    val_set = set(indices[:n_val])

    tasks = [
        (int(args.seed), idx, "val" if idx in val_set else "train", str(output_dir))
        for idx in range(args.count)
    ]

    t0 = time.monotonic()
    if args.workers == 1 or args.count == 1:
        results = [_generate_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_generate_one, tasks))
    elapsed = time.monotonic() - t0

    data_yaml = _write_data_yaml(output_dir)
    managed_files: List[str] = ["data.yaml"]
    total_lids = 0
    total_empty = 0
    for img_rel, lbl_rel, n_lid, n_empty in results:
        managed_files.append(img_rel)
        managed_files.append(lbl_rel)
        total_lids += n_lid
        total_empty += n_empty

    summary = {
        "script": "draw_boxes.py",
        "seed": int(args.seed),
        "count": int(args.count),
        "train": int(args.count - n_val),
        "val": int(n_val),
        "classes": list(CLASSES),
        "label_counts": {"lid": total_lids, "empty_slot": total_empty},
        "elapsed_s": round(elapsed, 3),
        "files": managed_files,
    }
    (output_dir / SUMMARY_NAME).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Drew {args.count} image(s) in {elapsed:.2f}s ({elapsed / args.count:.3f}s/img): "
        f"train={args.count - n_val}, val={n_val}, lids={total_lids}, empty_slot={total_empty}"
    )
    print(f"Wrote {data_yaml}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw synthetic open-box training pictures and YOLO labels.",
    )
    parser.add_argument("-o", "--output", default="data/drawn", help="Output dataset directory (default: data/drawn).")
    parser.add_argument("--count", type=int, default=1500, help="Number of images to draw (default: 1500).")
    parser.add_argument("--val", type=float, default=0.1, help="Validation share in [0, 1) (default: 0.1).")
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1).")
    parser.add_argument("--overwrite", action="store_true", help="Delete only files made by this script and regenerate.")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes (default: 4).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
