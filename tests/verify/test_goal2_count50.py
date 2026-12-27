"""Sonnet's checks of the 50 count and output safety. Fake detector, drawn boxes, no model."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "backend")]

import split_dataset  # noqa: E402
from capqc.config import load_config  # noqa: E402
from capqc.contracts import Status  # noqa: E402
from capqc.lid_counter import LidCounter  # noqa: E402

IMG = np.zeros((2600, 1600, 3), np.uint8)
ALL = [(r, c) for r in range(10) for c in range(5)]


class Fake:
    names = {"lid", "empty_slot"}

    def __init__(self, frame):
        self.frame = frame

    def detect(self, image):
        return list(self.frame)


def det(rc, name="lid", conf=0.9):
    return (name, 300.0 + 200 * rc[1], 300.0 + 200 * rc[0], 90.0, conf)


def run(frame, sample=None):
    counter = LidCounter(load_config(), detector=Fake(frame), sample=sample)
    return [counter.update(IMG) for _ in range(5)][-1]


def box(*hidden):
    return [det(s) for s in ALL if s not in hidden]


def test_duplicate_of_a_neighbour_does_not_fill_a_hidden_slot():
    dup = det((8 - 0.54, 1), conf=0.6)   # 1.2 radius from lid (8,1), toward hidden (7,1)
    assert run(box((7, 1)) + [dup]).status is not Status.GREEN


def test_stray_lid_beside_a_hidden_slot_is_not_counted():
    assert run(box((7, 1)) + [det((7.4, 1), conf=0.6)]).status is not Status.GREEN


def test_hidden_row_with_loose_lids_on_the_other_side_is_not_green():
    row = [(0, c) for c in range(5)]
    assert run(box(*row) + [det((10, c)) for c in range(5)]).status is not Status.GREEN


def test_hidden_row_and_one_false_hole_outside_is_not_red():
    row = [(0, c) for c in range(5)]
    assert run(box(*row) + [det((10, 2), "empty_slot")]).status is Status.AMBER


def test_one_box_over_two_touching_lids_does_not_hide_an_extra():
    lid = lambda x, r=40.0, c=0.8: ("lid", x, 300.0, r, c)
    six = [lid(100), lid(180)] + [lid(400 + 150 * i) for i in range(4)]
    assert run(six + [lid(140, 60.0, 0.95)], sample=5).status is not Status.GREEN


def labelled(root):
    for name in ("images", "labels"):
        (root / name).mkdir(parents=True)
    for video in range(5):
        cv2.imwrite(str(root / f"images/box_{video:02d}_f000.jpg"), np.zeros((16, 16, 3), np.uint8))
        (root / f"labels/box_{video:02d}_f000.txt").write_text("0 0.5 0.5 0.1 0.1\n")


def split(source, output):
    try:
        split_dataset.run(split_dataset.build_parser().parse_args(
            [str(source), "-o", str(output), "--overwrite"]))
    except Exception:
        pass


def hand_labels(root):
    return len(list(root.rglob("*.txt")))


def test_output_spelled_in_other_case_keeps_hand_labels(tmp_path):
    labelled(tmp_path / "Data")
    if not (tmp_path / "data").exists():
        pytest.skip("case-sensitive file system")
    split(tmp_path / "Data", tmp_path / "data")
    assert hand_labels(tmp_path / "Data") == 5


def test_symlinked_input_folders_keep_hand_labels(tmp_path):
    labelled(tmp_path / "real")
    (tmp_path / "in").mkdir()
    for name in ("images", "labels"):
        (tmp_path / "in" / name).symlink_to(tmp_path / "real" / name)
    split(tmp_path / "in", tmp_path / "real")
    assert hand_labels(tmp_path / "real") == 5
