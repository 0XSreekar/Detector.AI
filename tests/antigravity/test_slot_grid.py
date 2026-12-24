"""Unit tests for pure-geometry 10 x 5 slot grid fitting and assignment."""
from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest

from capqc.slot_grid import Detection, Slot, assign, fit_grid


def _make_grid_points(
    rows: int = 10,
    cols: int = 5,
    pitch_row: float = 100.0,
    pitch_col: float = 100.0,
    angle_deg: float = 0.0,
    center: Tuple[float, float] = (1000.0, 1000.0),
    perspective: float = 0.0,
    jitter: float = 0.0,
    seed: int = 0,
) -> Dict[Slot, Tuple[float, float]]:
    """Generate synthetic (row, col) -> (x, y) coordinates with rotation, perspective, and jitter."""
    rng = np.random.default_rng(seed)
    base_pts: List[List[float]] = []
    slots: List[Slot] = []
    half_h = 0.5 * (rows - 1) * pitch_row
    half_w = 0.5 * (cols - 1) * pitch_col

    for r in range(rows):
        for c in range(cols):
            x = c * pitch_col - half_w
            y = r * pitch_row - half_h
            if jitter > 0.0:
                x += float(rng.uniform(-jitter * pitch_col, jitter * pitch_col))
                y += float(rng.uniform(-jitter * pitch_row, jitter * pitch_row))
            base_pts.append([x, y])
            slots.append((r, c))

    pts = np.array(base_pts, dtype=np.float64)

    if perspective != 0.0:
        src = np.array(
            [
                [-half_w, -half_h],
                [half_w, -half_h],
                [half_w, half_h],
                [-half_w, half_h],
            ],
            dtype=np.float32,
        )
        shrink = perspective * half_w
        dst = np.array(
            [
                [-half_w + shrink, -half_h * (1.0 - 0.5 * perspective)],
                [half_w - shrink, -half_h * (1.0 - 0.5 * perspective)],
                [half_w + shrink * 0.5, half_h * (1.0 + 0.3 * perspective)],
                [-half_w - shrink * 0.5, half_h * (1.0 + 0.3 * perspective)],
            ],
            dtype=np.float32,
        )
        h_persp = cv2.getPerspectiveTransform(src, dst)
        pts = cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), h_persp).reshape(-1, 2)

    rad = math.radians(angle_deg)
    rot = np.array(
        [[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]],
        dtype=np.float64,
    )
    pts = pts @ rot.T + np.array(center, dtype=np.float64)
    return {slot: (float(pt[0]), float(pt[1])) for slot, pt in zip(slots, pts)}


def _to_dets(
    slot_map: Dict[Slot, Tuple[float, float]],
    empty_slots: Set[Slot] = frozenset(),  # type: ignore[assignment]
    omit_slots: Set[Slot] = frozenset(),  # type: ignore[assignment]
    radius: float = 42.0,
) -> List[Detection]:
    dets: List[Detection] = []
    for slot, (x, y) in slot_map.items():
        if slot in omit_slots:
            continue
        name = "empty_slot" if slot in empty_slots else "lid"
        dets.append((name, x, y, radius, 0.92))
    return dets


def _same_up_to_180(got: Set[Slot], expected: Set[Slot], rows: int = 10, cols: int = 5) -> bool:
    flipped = {(rows - 1 - r, cols - 1 - c) for r, c in expected}
    return got == expected or got == flipped


def test_fit_grid_upright_and_orientation() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, pitch_row=100.0, pitch_col=95.0, angle_deg=0.0)
    fit = fit_grid(list(slot_map.values()), rows=10, cols=5)
    assert fit.ok is True
    assert fit.ambiguous is False
    assert fit.centers is not None
    assert fit.centers.shape == (10, 5, 2)
    # 10 rows along the long side, 5 cols along the short side.
    row_span = float(np.linalg.norm(fit.centers[9, 0] - fit.centers[0, 0]))
    col_span = float(np.linalg.norm(fit.centers[0, 4] - fit.centers[0, 0]))
    assert row_span > col_span
    assert pytest.approx(fit.spacing_row, rel=0.05) == 100.0
    assert pytest.approx(fit.spacing_col, rel=0.05) == 95.0


@pytest.mark.parametrize("angle_deg", [0, 17, 37, 45, 90, 123, 180, 217, 270, 341])
def test_fit_grid_any_angle(angle_deg: float) -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=angle_deg)
    dets = _to_dets(slot_map)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, f"Failed at angle {angle_deg}: {fit.reason}"
    assert fit.ambiguous is False

    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 50
    assert res.empty == ()
    assert res.hidden == ()
    assert res.extra_lids == ()


def test_fit_grid_uneven_rows_and_perspective() -> None:
    slot_map = _make_grid_points(
        rows=10,
        cols=5,
        angle_deg=23.0,
        perspective=0.16,
        jitter=0.18,
        seed=42,
    )
    dets = _to_dets(slot_map)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    assert fit.ambiguous is False

    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 50
    assert len(res.empty) == 0
    assert len(res.hidden) == 0
    assert len(res.extra_lids) == 0


def test_fit_grid_orientation_when_col_pitch_is_wider() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, pitch_row=80.0, pitch_col=120.0, angle_deg=35.0)
    fit = fit_grid(list(slot_map.values()), rows=10, cols=5)
    assert fit.ok is True, fit.reason
    assert fit.centers is not None
    assert fit.centers.shape == (10, 5, 2)
    assert pytest.approx(fit.spacing_row, rel=0.08) == 80.0
    assert pytest.approx(fit.spacing_col, rel=0.08) == 120.0


def test_fit_grid_ambiguous_missing_outer_row() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=12.0)
    omit = {(0, c) for c in range(5)}
    dets = _to_dets(slot_map, omit_slots=omit)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is False
    assert fit.ambiguous is True
    assert "ambiguous" in fit.reason.lower()


def test_fit_grid_ambiguous_missing_outer_col() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=65.0)
    omit = {(r, 4) for r in range(10)}
    dets = _to_dets(slot_map, omit_slots=omit)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is False
    assert fit.ambiguous is True
    assert "ambiguous" in fit.reason.lower()


def test_fit_grid_outer_row_of_holes_is_not_ambiguous() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=5.0)
    holes = {(0, c) for c in range(5)}
    dets = _to_dets(slot_map, empty_slots=holes)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    assert fit.ambiguous is False

    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 45
    assert _same_up_to_180(set(res.empty), holes)
    assert res.hidden == ()


def test_fit_grid_missing_middle_row_is_not_ambiguous() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=0.0)
    hidden = {(4, c) for c in range(5)}
    dets = _to_dets(slot_map, omit_slots=hidden)
    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    assert fit.ambiguous is False

    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 45
    assert _same_up_to_180(set(res.hidden), hidden)


@pytest.mark.parametrize("count", [0, 3, 10, 20])
def test_fit_grid_too_few_points(count: int) -> None:
    slot_map = _make_grid_points(rows=10, cols=5)
    pts = list(slot_map.values())[:count]
    fit = fit_grid(pts, rows=10, cols=5)
    assert fit.ok is False
    assert fit.ambiguous is False
    assert "too few" in fit.reason.lower()


def test_assign_holes_hidden_and_extra_lid() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=0.0)
    holes = {(1, 2), (7, 4)}
    hidden = {(5, 0)}
    dets = _to_dets(slot_map, empty_slots=holes, omit_slots=hidden)
    dets.append(("lid", 1600.0, 1000.0, 42.0, 0.90))
    extra_idx = len(dets) - 1

    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 47
    assert _same_up_to_180(set(res.empty), holes)
    assert _same_up_to_180(set(res.hidden), hidden)
    assert res.extra_lids == (extra_idx,)


def test_assign_extra_lid_adjacent_to_box() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, pitch_row=100.0, pitch_col=100.0, angle_deg=0.0)
    dets = _to_dets(slot_map)
    x_ref, y_ref = slot_map[(9, 2)]
    dets.append(("lid", x_ref, y_ref + 100.0, 42.0, 0.88))
    extra_idx = len(dets) - 1

    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 50
    assert res.empty == ()
    assert res.hidden == ()
    assert res.extra_lids == (extra_idx,)


def test_assign_conflict_lid_and_hole_same_slot_is_hidden() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, angle_deg=0.0)
    dets = _to_dets(slot_map)
    cx, cy = slot_map[(4, 2)]
    dets.append(("empty_slot", cx, cy, 42.0, 0.85))

    fit = fit_grid([(x, y) for _, x, y, _, _ in dets], rows=10, cols=5)
    assert fit.ok is True, fit.reason
    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 49
    assert len(res.empty) == 0
    assert _same_up_to_180(set(res.hidden), {(4, 2)})


def test_assign_on_failed_fit_does_not_guess() -> None:
    fit = fit_grid([(10.0, 10.0), (20.0, 20.0)], rows=10, cols=5)
    res = assign(fit, [("lid", 10.0, 10.0, 5.0, 0.9), ("lid", 20.0, 20.0, 5.0, 0.9)])
    assert res.ok is False
    assert res.filled == ()
    assert res.empty == ()
    assert len(res.hidden) == 50


def test_assign_lid_distance_bands() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, pitch_row=100.0, pitch_col=100.0, angle_deg=0.0)
    fit = fit_grid(list(slot_map.values()), rows=10, cols=5)
    assert fit.ok is True

    # (2, 2): 0.30 pitch -> filled; (5, 2): 0.40 pitch -> hidden, not extra; extra at 0.55 outside.
    cx_fill, cy_fill = slot_map[(2, 2)]
    cx_mid, cy_mid = slot_map[(5, 2)]
    cx_out, cy_out = slot_map[(9, 2)]
    dets = _to_dets(slot_map, omit_slots={(2, 2), (5, 2)})
    dets.append(("lid", cx_fill + 30.0, cy_fill, 40.0, 0.90))
    dets.append(("lid", cx_mid + 40.0, cy_mid, 40.0, 0.90))
    dets.append(("lid", cx_out, cy_out + 55.0, 40.0, 0.90))
    extra_idx = len(dets) - 1

    res = assign(fit, dets)
    assert res.ok is True
    assert len(res.filled) == 49
    assert _same_up_to_180(set(res.hidden), {(5, 2)})
    assert res.empty == ()
    assert res.extra_lids == (extra_idx,)


def test_assign_outer_edge_with_partial_holes_is_ambiguous() -> None:
    slot_map = _make_grid_points(rows=10, cols=5, pitch_row=100.0, pitch_col=100.0, angle_deg=0.0)
    fit = fit_grid(list(slot_map.values()), rows=10, cols=5)
    assert fit.ok is True

    # Last row has 1 hole and 4 unseen slots (no lids) -> ambiguous.
    dets = _to_dets(
        slot_map,
        omit_slots={(9, 0), (9, 1), (9, 3), (9, 4)},
        empty_slots={(9, 2)},
    )
    res_row = assign(fit, dets)
    assert res_row.ok is False
    assert res_row.ambiguous is True
    assert "ambiguous" in res_row.reason.lower()

    # Last column has 2 holes and 8 unseen slots (no lids) -> ambiguous.
    dets_col = _to_dets(
        slot_map,
        omit_slots={(r, 4) for r in range(2, 10)},
        empty_slots={(0, 4), (1, 4)},
    )
    res_col = assign(fit, dets_col)
    assert res_col.ok is False
    assert res_col.ambiguous is True
    assert "ambiguous" in res_col.reason.lower()
