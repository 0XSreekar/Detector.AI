"""Sonnet's checks of the trained lid counter. The pictures are edited copies of photos the model was trained on."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "tests" / "integration")]

from test_circle_lids import FIVE, FLOOR, FULL, seen  # noqa: E402

from capqc.circle_lids import CircleLidDetector  # noqa: E402
from capqc.config import load_config  # noqa: E402
from capqc.contracts import AppState, Frame, Status  # noqa: E402
from capqc.lid_counter import LidCounter  # noqa: E402

cfg = load_config()
needs_model = pytest.mark.skipif(not Path(cfg["lids"]["model"]).is_file(),
                                 reason="models/lids.pt is not on this Mac (it is not in Git)")
CORNER, MIDDLE, EDGE = (297, 207), (594, 509), (697, 594)


@pytest.fixture(scope="module")
def detector():
    from capqc.trained_lids import TrainedLids
    return TrainedLids(cfg)


def count(detector, image):
    counter, result = LidCounter(cfg, detector), None
    for i in range(cfg["lids"]["frames"]):
        result = counter.update(Frame(image, i, i / 30)) or result
    return result


def holed(spots, cap=False, wire=False):
    image = FULL.copy()
    for x, y in spots:
        cv2.circle(image, (x, y), 51, (22, 30, 42), -1, cv2.LINE_AA)
        if cap:
            cv2.circle(image, (x, y), 45, (225, 228, 230), -1, cv2.LINE_AA)
        if wire:
            cv2.line(image, (x - 70, y - 12), (x + 70, y + 14), (20, 20, 20), 7, cv2.LINE_AA)
    return image


@needs_model
@pytest.mark.parametrize("spots", [[CORNER], [MIDDLE], [EDGE], [CORNER, MIDDLE, EDGE]])
@pytest.mark.parametrize("cap", [False, True])
def test_holes_are_not_green(detector, spots, cap):
    assert count(detector, seen(holed(spots, cap))).status is not Status.GREEN


@needs_model
@pytest.mark.parametrize("spot", [(394, 895), (489, 218), (603, 1137)])
def test_plain_disc_crossed_by_a_dark_wire_is_not_green(detector, spot):
    """Fails today: the wire is the dark mark the check looks for."""
    assert count(detector, seen(holed([spot], cap=True, wire=True))).status is not Status.GREEN


@needs_model
@pytest.mark.parametrize("image", [seen(FIVE), np.full((2160, 3840, 3), (38, 35, 35), np.uint8)],
                         ids=["five", "empty_belt"])
def test_no_green_without_a_full_box(detector, image):
    result = count(detector, image)
    assert result is None or result.status is not Status.GREEN


@needs_model
def test_empty_box_is_not_green(detector):
    image = FULL.copy()
    for _, x, y, r, _ in detector.detect(FULL):
        cv2.circle(image, (int(x), int(y)), 53, FLOOR, -1)
    assert count(detector, seen(image)).status is not Status.GREEN


@needs_model
@pytest.mark.parametrize("angle", [0, 90, 180, 225, 270])
def test_full_box_is_never_red(detector, angle):
    """225 degrees fails today: 49 of 50."""
    assert count(detector, seen(FULL, angle)).status is not Status.RED


def test_missing_model_file_falls_back(monkeypatch, tmp_path):
    from capqc import main, ocr_engine

    class Reader:
        def __init__(self, *_):
            pass

        def read_line(self, *_):
            return None

    monkeypatch.setattr(ocr_engine, "PrimaryReader", Reader)
    monkeypatch.setattr(ocr_engine, "BackupReader", Reader)
    other = {**cfg, "lids": {**cfg["lids"], "model": str(tmp_path / "none.pt")}}
    pipeline = main.build(other, AppState())
    assert isinstance(pipeline._counter._detector, CircleLidDetector)


@needs_model
@pytest.mark.parametrize("spot", [(490, 219), (496, 922), (497, 1142)])
def test_plain_disc_under_two_coloured_wires_is_not_green(detector, spot):
    image = holed([spot], cap=True)
    x, y = spot
    cv2.line(image, (x - 75, y - 24), (x + 75, y - 2), (30, 30, 200), 8, cv2.LINE_AA)
    cv2.line(image, (x - 75, y + 4), (x + 75, y + 26), (200, 80, 30), 8, cv2.LINE_AA)
    assert count(detector, seen(image)).status is not Status.GREEN
