"""Unit tests for LidCounter (sample mode and Goal 2 10 x 5 slot grid)."""
from __future__ import annotations

import copy
import math
import sys
import types
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pytest

from capqc.config import load_config
from capqc.contracts import Frame, ModelMissing, Status
from capqc.lid_counter import LidCounter, YoloLidDetector

Detection = Tuple[str, float, float, float, float]
Slot = Tuple[int, int]


class FakeDetector:
    def __init__(
        self,
        names: Set[str],
        script: Sequence[List[Detection]] = (),
    ) -> None:
        self.names: Set[str] = set(names)
        self._script = list(script)
        self._idx = 0

    def detect(self, image: np.ndarray) -> List[Detection]:
        if not self._script:
            return []
        item = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        return list(item)


def _lids(n: int, conf: float = 0.90) -> List[Detection]:
    return [("lid", 100.0 + i * 80.0, 200.0, 30.0, conf) for i in range(n)]


def _box_detections(
    rows: int = 10,
    cols: int = 5,
    pitch: float = 100.0,
    angle_deg: float = 0.0,
    center: Tuple[float, float] = (1000.0, 1000.0),
    empty_slots: Set[Slot] = frozenset(),  # type: ignore[assignment]
    hidden_slots: Set[Slot] = frozenset(),  # type: ignore[assignment]
    extra_offsets: Sequence[Tuple[float, float]] = (),
    shuffle_seed: int | None = None,
) -> List[Detection]:
    rad = math.radians(angle_deg)
    rot = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    half_h = 0.5 * (rows - 1) * pitch
    half_w = 0.5 * (cols - 1) * pitch

    dets: List[Detection] = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in hidden_slots:
                continue
            local = np.array([c * pitch - half_w, r * pitch - half_h])
            xy = rot @ local + np.array(center)
            name = "empty_slot" if (r, c) in empty_slots else "lid"
            dets.append((name, float(xy[0]), float(xy[1]), 42.0, 0.92))

    for ox, oy in extra_offsets:
        xy = rot @ np.array([ox, oy]) + np.array(center)
        dets.append(("lid", float(xy[0]), float(xy[1]), 42.0, 0.90))

    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        order = rng.permutation(len(dets))
        dets = [dets[int(i)] for i in order]
    return dets


def _same_up_to_180(got: Set[Slot], expected: Set[Slot], rows: int = 10, cols: int = 5) -> bool:
    flipped = {(rows - 1 - r, cols - 1 - c) for r, c in expected}
    return got == expected or got == flipped


def _frame(index: int = 0) -> Frame:
    return Frame(
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        index=index,
        timestamp=float(index) * 0.033,
    )


def _cfg(tmp_path: Path) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["lids"]["model"] = str(tmp_path / "does_not_exist.pt")
    return cfg


def test_missing_model_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ModelMissing):
        LidCounter(cfg, sample=5)


def test_detector_missing_lid_class_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"empty_slot"})
    with pytest.raises(ModelMissing):
        LidCounter(cfg, detector=detector, sample=5)


def test_full_count_rejects_lid_only_detector(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"})
    with pytest.raises(ModelMissing, match="empty_slot"):
        LidCounter(cfg, detector=detector)


def test_invalid_sample_count_raises(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"})
    with pytest.raises(ValueError):
        LidCounter(cfg, detector=detector, sample=-1)
    with pytest.raises(ValueError):
        LidCounter(cfg, detector=detector, sample=True)  # type: ignore[arg-type]


def test_sample_mode_5_lids_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(5)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    for i in range(4):
        assert counter.update(_frame(i)) is None
        overlays = counter.overlays()
        assert len(overlays) == 5
        assert all(ov.kind == "circle" and ov.status == Status.NONE for ov in overlays)

    result = counter.update(_frame(4))
    assert result is not None
    assert result.status == Status.GREEN
    assert result.count == 5
    assert result.expected == 5
    assert result.missing == ()
    assert result.hidden == ()
    assert result.extra == 0
    assert result.votes == 5
    assert result.frames == 5
    assert len(result.lids) == 5


def test_sample_mode_4_lids_red(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(4)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 4
    assert result.expected == 5
    assert result.extra == 0
    assert result.votes == 5
    assert result.frames == 5
    assert "Expected 5" in result.reason
    assert "4" in result.reason


def test_sample_mode_6_lids_red_with_extra(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    detector = FakeDetector({"lid"}, script=[_lids(6)] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 6
    assert result.expected == 5
    assert result.extra == 1


def test_sample_mode_agree_4_of_5_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    script = [_lids(5), _lids(5), _lids(4), _lids(5), _lids(5)]
    detector = FakeDetector({"lid"}, script=script)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.GREEN
    assert result.count == 5
    assert result.votes == 4
    assert result.frames == 5


def test_sample_mode_changing_frames_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    script = [_lids(5), _lids(4), _lids(5), _lids(3), _lids(4)]
    detector = FakeDetector({"lid"}, script=script)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.AMBER
    assert result.votes == 2
    assert result.frames == 5
    assert result.extra == 0


def test_low_confidence_and_empty_slot_ignored_in_sample_mode(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    min_conf = float(cfg["lids"]["min_confidence"])
    mixed = _lids(4, conf=0.90) + [
        ("lid", 500.0, 200.0, 30.0, max(0.0, min_conf - 0.15)),
        ("empty_slot", 580.0, 200.0, 30.0, 0.95),
    ]
    detector = FakeDetector({"lid", "empty_slot"}, script=[mixed] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    result = None
    for i in range(5):
        result = counter.update(_frame(i))

    assert result is not None
    assert result.status == Status.RED
    assert result.count == 4
    assert len(result.lids) == 4


def test_overlays_and_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = [("lid", 123.4, 234.6, 28.2, 0.88), ("lid", 300.0, 250.0, 30.0, 0.92)]
    detector = FakeDetector({"lid"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector, sample=2)

    for i in range(5):
        counter.update(_frame(i))

    overlays = counter.overlays()
    assert len(overlays) == 2
    assert overlays[0].kind == "circle"
    assert overlays[0].points == ((123, 235),)
    assert overlays[0].radius == 28
    assert overlays[0].status == Status.GREEN

    counter.reset()
    assert counter.overlays() == []
    assert counter.update(_frame(5)) is None


def test_full_grid_50_lids_green_and_returns_every_frame_once_full(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections(angle_deg=18.0)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 7)
    counter = LidCounter(cfg, detector=detector)

    for i in range(4):
        assert counter.update(_frame(i)) is None

    for i in range(4, 7):
        res = counter.update(_frame(i))
        assert res is not None
        assert res.status == Status.GREEN
        assert res.count == 50
        assert res.expected == 50
        assert res.missing == ()
        assert res.hidden == ()
        assert res.extra == 0
        assert res.votes == 5
        assert res.frames == 5


@pytest.mark.parametrize("num_holes", [1, 2, 3, 4, 5])
def test_full_grid_one_to_five_seen_holes_red(tmp_path: Path, num_holes: int) -> None:
    cfg = _cfg(tmp_path)
    hole_candidates: List[Slot] = [(0, 1), (2, 3), (5, 0), (7, 4), (9, 2)]
    holes = set(hole_candidates[:num_holes])
    dets = _box_detections(empty_slots=holes)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 50 - num_holes
    assert res.expected == 50
    assert res.extra == 0
    assert res.hidden == ()
    assert _same_up_to_180(set(res.missing), holes)
    assert f"Expected 50, Found {50 - num_holes}" in res.reason


def test_full_grid_one_hidden_slot_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hidden = {(3, 2)}
    dets = _box_detections(hidden_slots=hidden)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.count == 49
    assert res.missing == ()
    assert _same_up_to_180(set(res.hidden), hidden)
    assert "move the wires" in res.reason.lower()


def test_full_grid_hole_and_hidden_red_names_both(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    holes = {(2, 1)}
    hidden = {(6, 3)}
    dets = _box_detections(empty_slots=holes, hidden_slots=hidden)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 48
    assert _same_up_to_180(set(res.missing), holes)
    assert _same_up_to_180(set(res.hidden), hidden)
    low = res.reason.lower()
    assert "empty" in low or "hole" in low
    assert "hidden" in low


def test_full_grid_51_lids_red(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections(extra_offsets=[(0.0, 550.0)])  # adjacent past row 9
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 51
    assert res.expected == 50
    assert res.extra == 1
    assert "extra" in res.reason.lower()


def test_full_grid_hole_and_extra_total_50_still_red(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    holes = {(2, 2)}
    dets = _box_detections(empty_slots=holes, extra_offsets=[(500.0, 0.0)])
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 50
    assert res.extra == 1
    assert _same_up_to_180(set(res.missing), holes)


def test_full_grid_ambiguous_missing_outer_row_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    outer_row = {(0, c) for c in range(5)}
    dets = _box_detections(hidden_slots=outer_row)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert "ambiguous" in res.reason.lower()


def test_full_grid_too_few_points_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _lids(5)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert "too few" in res.reason.lower()


def test_full_grid_tracks_slots_across_movement_and_reordering(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    holes = {(1, 0)}
    script = [
        _box_detections(
            angle_deg=86.0 + i * 2.0,  # crosses 90° horizontal canonical boundary
            center=(980.0 + i * 18.0, 1020.0 - i * 12.0),
            empty_slots=holes,
            shuffle_seed=100 + i,
        )
        for i in range(5)
    ]
    detector = FakeDetector({"lid", "empty_slot"}, script=script)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 49
    assert res.votes == 5
    assert res.hidden == ()
    assert _same_up_to_180(set(res.missing), holes)


def test_full_grid_per_slot_voting_and_disagreement(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    full = _box_detections()
    one_hidden = _box_detections(hidden_slots={(4, 1)})
    one_hole = _box_detections(empty_slots={(4, 1)})

    # 4/5 filled, 1/5 hidden -> GREEN with votes=4.
    det_green = FakeDetector({"lid", "empty_slot"}, script=[full, full, one_hidden, full, full])
    c_green = LidCounter(cfg, detector=det_green)
    res_g = None
    for i in range(5):
        res_g = c_green.update(_frame(i))
    assert res_g is not None
    assert res_g.status == Status.GREEN
    assert res_g.votes == 4

    # 3 filled vs 2 empty -> AMBER (frames disagree on slot).
    det_amber = FakeDetector({"lid", "empty_slot"}, script=[full, one_hole, full, one_hole, full])
    c_amber = LidCounter(cfg, detector=det_amber)
    res_a = None
    for i in range(5):
        res_a = c_amber.update(_frame(i))
    assert res_a is not None
    assert res_a.status == Status.AMBER
    assert res_a.missing == ()
    assert _same_up_to_180(set(res_a.hidden), {(4, 1)})


def test_full_grid_overlays_and_reset(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections(hidden_slots={(2, 3)}, extra_offsets=[(500.0, 0.0)])
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    for i in range(5):
        counter.update(_frame(i))

    overlays = counter.overlays()
    assert any(ov.status == Status.AMBER and ov.text == "?" for ov in overlays)
    assert any(ov.status == Status.RED and ov.text == "extra" for ov in overlays)
    assert any(ov.status == Status.GREEN for ov in overlays)

    counter.reset()
    assert counter.overlays() == []
    assert counter.update(_frame(5)) is None


def test_sample_mode_duplicate_detection_not_false_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    # 4 real lids plus a second detection 1 px away on lid 0 (confidence 0.60).
    dets = _lids(4, conf=0.92) + [("lid", 101.0, 200.0, 30.0, 0.60)]
    detector = FakeDetector({"lid"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.RED
    assert res.count == 4
    assert res.expected == 5
    assert len(res.lids) == 4


def test_sample_mode_touching_neighbouring_lids_stay_two(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    # Two touching lids of radius 40 have centres 80 px apart (2 * r).
    dets: List[Detection] = [
        ("lid", 100.0, 200.0, 40.0, 0.92),
        ("lid", 180.0, 200.0, 40.0, 0.88),
    ]
    detector = FakeDetector({"lid"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector, sample=2)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.GREEN
    assert res.count == 2
    assert len(res.lids) == 2


def test_full_grid_duplicate_lid_not_false_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    # 49 real lids (slot (4, 2) hidden) plus a duplicate detection 1 px away on (4, 1).
    dets = _box_detections(hidden_slots={(4, 2)})
    ref_x, ref_y = next((x, y) for name, x, y, _, _ in dets if name == "lid")
    dets.append(("lid", ref_x + 1.0, ref_y, 42.0, 0.60))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.count == 49
    assert res.missing == ()
    assert len(res.hidden) == 1
    assert res.extra == 0


def test_full_grid_duplicate_lid_on_full_box_not_extra(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections()
    ref_x, ref_y = dets[0][1], dets[0][2]
    dets.append(("lid", ref_x + 1.0, ref_y, 42.0, 0.60))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.GREEN
    assert res.count == 50
    assert res.extra == 0


@pytest.mark.parametrize("factor", [1.2, 1.4])
def test_full_grid_duplicate_at_1_2_and_1_4_radius_does_not_fill_hidden(
    tmp_path: Path,
    factor: float,
) -> None:
    cfg = _cfg(tmp_path)
    hidden = (4, 2)
    dets = _box_detections(hidden_slots={hidden})
    # Neighbour (5, 2) sits 100 px below (4, 2); offset dup upward toward (4, 2).
    # Use radius=42 so factor*42 is 50.4 (1.2r) or 58.8 (1.4r), strictly closer than 1.5*42=63.
    nbr = next((x, y, r) for name, x, y, r, _ in dets if name == "lid" and abs(y - 1050.0) < 1.0 and abs(x - 1000.0) < 1.0)
    dets.append(("lid", nbr[0], nbr[1] - factor * nbr[2], nbr[2], 0.60))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.count == 49
    assert len(res.hidden) == 1
    assert res.missing == ()
    assert res.extra == 0


def test_sample_mode_big_box_over_two_touching_lids_is_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    lid = lambda x, r=40.0, c=0.80: ("lid", x, 300.0, r, c)
    six = [lid(100.0), lid(180.0)] + [lid(400.0 + 150.0 * i) for i in range(4)]
    big_box = lid(140.0, r=60.0, c=0.95)  # exactly 1.5x median radius (40.0)
    detector = FakeDetector({"lid"}, script=[six + [big_box]] * 5)
    counter = LidCounter(cfg, detector=detector, sample=5)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert len(res.lids) == 6  # unreliable box did not merge the touching pair
    assert any(ov.status == Status.AMBER and ov.text == "?" for ov in counter.overlays())


def test_sample_mode_single_unreliable_frame_prevents_green(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    clean = [("lid", 100.0 + i * 100.0, 200.0, 40.0, 0.90) for i in range(5)]
    with_tiny = clean + [("lid", 700.0, 200.0, 20.0, 0.95)]  # 0.5x median <= 0.6x
    script = [clean, clean, clean, clean, with_tiny]
    detector = FakeDetector({"lid"}, script=script)
    counter = LidCounter(cfg, detector=detector, sample=5)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert "unreliable" in res.reason.lower()


def test_full_grid_big_box_hides_touched_slots(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections(pitch=200.0)
    dets = [(n, x, y, 90.0, c) for n, x, y, _, c in dets]
    # Place a big box (r=135 = 1.5 * 90) centered between (4, 2) and (5, 2).
    cx = 1000.0
    cy_4 = 1000.0 - 0.5 * 200.0
    cy_5 = 1000.0 + 0.5 * 200.0
    big_box = ("lid", cx, 0.5 * (cy_4 + cy_5), 135.0, 0.99)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets + [big_box]] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.missing == ()
    assert res.extra == 0
    assert _same_up_to_180(set(res.hidden), {(4, 2), (5, 2)})
    assert res.count == 48


def test_full_grid_tiny_lid_hides_touched_slot(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections(pitch=200.0)
    dets = [(n, x, y, 90.0, c) for n, x, y, _, c in dets]
    # Tiny detection (r=40 < 0.6 * 90 = 54) right on slot (3, 1).
    tx = 1000.0 + (1 - 2) * 200.0
    ty = 1000.0 + (3 - 4.5) * 200.0
    tiny = ("lid", tx, ty, 40.0, 0.99)
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets + [tiny]] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.missing == ()
    assert res.extra == 0
    assert _same_up_to_180(set(res.hidden), {(3, 1)})
    assert res.count == 49


def test_full_grid_hidden_outer_row_and_false_hole_outside_is_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hidden_row = {(0, c) for c in range(5)}
    dets = _box_detections(pitch=200.0, hidden_slots=hidden_row)
    # Place a single false empty_slot one pitch past row 9 at col 2.
    hole_y = 1000.0 + (10 - 4.5) * 200.0
    dets.append(("empty_slot", 1000.0, hole_y, 90.0, 0.90))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert "ambiguous" in res.reason.lower()


def test_full_grid_hidden_outer_col_and_false_hole_outside_is_amber(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hidden_col = {(r, 0) for r in range(10)}
    dets = _box_detections(pitch=200.0, hidden_slots=hidden_col)
    hole_x = 1000.0 + (5 - 2) * 200.0
    dets.append(("empty_slot", hole_x, 1000.0 - 0.5 * 200.0, 90.0, 0.90))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert "ambiguous" in res.reason.lower()


def test_full_grid_lid_and_empty_slot_same_place_is_hidden(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections()
    # Add an empty_slot at the exact position of slot (4, 2).
    conflict_slot = (4, 2)
    target_idx = conflict_slot[0] * 5 + conflict_slot[1]
    _, cx, cy, cr, _ = dets[target_idx]
    dets.append(("empty_slot", cx, cy, cr, 0.85))
    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.count == 49
    assert res.missing == ()
    assert _same_up_to_180(set(res.hidden), {conflict_slot})
    # Overlay must never show a red "empty" ring on a conflicted/hidden slot.
    assert not any(ov.status == Status.RED and ov.text == "empty" for ov in counter.overlays())


def test_full_grid_many_lid_and_empty_slot_conflicts_still_fits(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    dets = _box_detections()
    conflicts: Set[Slot] = set()
    for r in range(6):
        for c in range(5):
            idx = r * 5 + c
            _, cx, cy, cr, _ = dets[idx]
            dets.append(("empty_slot", cx + 1.0, cy, cr, 0.80))
            conflicts.add((r, c))

    detector = FakeDetector({"lid", "empty_slot"}, script=[dets] * 5)
    counter = LidCounter(cfg, detector=detector)

    res = None
    for i in range(5):
        res = counter.update(_frame(i))

    assert res is not None
    assert res.status == Status.AMBER
    assert res.missing == ()
    assert res.count == 20
    assert _same_up_to_180(set(res.hidden), conflicts)


@pytest.mark.parametrize(
    ("mps_avail", "cuda_avail", "expected_device"),
    [
        (True, True, "mps"),
        (True, False, "mps"),
        (False, True, "0"),
        (False, False, "cpu"),
    ],
)
def test_yolo_detector_selects_device_once_and_passes_to_predict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mps_avail: bool,
    cuda_avail: bool,
    expected_device: str,
) -> None:
    model_file = tmp_path / "lids.pt"
    model_file.write_bytes(b"fake")

    mps_calls = 0
    cuda_calls = 0
    predict_calls: List[dict] = []

    def fake_mps_available() -> bool:
        nonlocal mps_calls
        mps_calls += 1
        return mps_avail

    def fake_cuda_available() -> bool:
        nonlocal cuda_calls
        cuda_calls += 1
        return cuda_avail

    fake_torch = types.ModuleType("torch")
    fake_torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=fake_mps_available)
    )
    fake_torch.cuda = types.SimpleNamespace(is_available=fake_cuda_available)

    class FakeYOLO:
        def __init__(self, path: str) -> None:
            self.path = path
            self.names = {0: "lid"}

        def predict(self, **kwargs: object) -> list:
            predict_calls.append(dict(kwargs))
            return []

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    detector = YoloLidDetector(model_file, image_size=1280, min_confidence=0.40)
    assert detector._device == expected_device
    mps_calls_after_init = mps_calls
    cuda_calls_after_init = cuda_calls
    assert mps_calls_after_init == 1
    assert cuda_calls_after_init == (0 if mps_avail else 1)

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detector.detect(image) == []
    assert detector.detect(image) == []

    assert len(predict_calls) == 2
    assert predict_calls[0]["device"] == expected_device
    assert predict_calls[1]["device"] == expected_device
    assert predict_calls[0]["imgsz"] == 1280
    assert predict_calls[0]["conf"] == 0.40
    assert mps_calls == mps_calls_after_init
    assert cuda_calls == cuda_calls_after_init
