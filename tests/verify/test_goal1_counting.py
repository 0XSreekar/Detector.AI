"""Sonnet's checks of the Goal 1 counting code. Fake detector and tiny drawn videos, no model."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "backend")]

import demo_count  # noqa: E402
import extract_frames  # noqa: E402
import split_dataset  # noqa: E402
import train_lids  # noqa: E402
from capqc.config import load_config  # noqa: E402
from capqc.contracts import ModelMissing, Status  # noqa: E402
from capqc.lid_counter import LidCounter  # noqa: E402

IMG = np.zeros((720, 1280, 3), np.uint8)


def lids(n, conf=0.9, name="lid"):
    return [(name, 100.0 + 150 * i, 300.0, 40.0, conf) for i in range(n)]


class Fake:
    def __init__(self, frames, names=("lid",)):
        self.queue, self.names = list(frames), set(names)

    def detect(self, image):
        return self.queue.pop(0)


def run(frames, sample=5, names=("lid",)):
    c = LidCounter(load_config(), detector=Fake(frames, names), sample=sample)
    return [c.update(IMG) for _ in frames], c


@pytest.mark.parametrize("seq,status", [
    ([5, 5, 5, 4, 4], Status.AMBER),   # 3 of 5
    ([5, 5, 5, 5, 4], Status.GREEN),   # 4 of 5
    ([4, 4, 4, 4, 5], Status.RED),
    ([6, 6, 6, 6, 6], Status.RED),
    ([0, 0, 0, 0, 0], Status.RED),
])
def test_vote_edges(seq, status):
    out, _ = run([lids(n) for n in seq])
    assert out[:4] == [None] * 4 and out[4].status is status


def test_window_slides_five_to_four():
    out, _ = run([lids(n) for n in [5] * 5 + [4] * 4])
    assert [r.status for r in out[4:]] == [
        Status.GREEN, Status.GREEN, Status.AMBER, Status.AMBER, Status.RED]


def test_empty_slot_and_low_confidence_not_counted():
    frame = lids(4) + lids(1, 0.39) + lids(1, 0.99, "empty_slot")
    out, _ = run([frame] * 5, names=("lid", "empty_slot"))
    assert out[-1].status is Status.RED and out[-1].count == 4


def test_two_boxes_on_one_lid_must_not_make_green():
    frame = lids(4) + [("lid", 101.0, 301.0, 40.0, 0.6)]   # 4 lids, one detected twice
    out, _ = run([frame] * 5)
    assert out[-1].status is not Status.GREEN


def test_reset_forgets_window():
    out, c = run([lids(5)] * 5)
    assert out[-1].status is Status.GREEN
    c.reset()
    c._detector.queue = [lids(5)] * 4
    assert [c.update(IMG) for _ in range(4)] == [None] * 4 and c.overlays()


def test_lid_only_model_refused_for_full_count():
    with pytest.raises(ModelMissing):
        LidCounter(load_config(), detector=Fake([]))


def test_missing_model_shows_no_count(tmp_path, capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda *a: shown.append(a))
    rc = demo_count.main(["--source", "x.mp4", "--sample", "5", "--model", str(tmp_path / "no.pt")])
    assert rc == 1 and not shown and "not trained" in capsys.readouterr().err


@pytest.mark.parametrize("width", [640, 1280])
def test_sample_mode_banner_visible(width):
    img = np.zeros((width * 9 // 16, width, 3), np.uint8)
    on = demo_count.draw_demo_frame(img, [], None, 5, True)
    off = demo_count.draw_demo_frame(img, [], None, 5, False)
    assert (on[:80, :200] != off[:80, :200]).sum() > 200


def video(path, n=60, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    rng = np.random.default_rng(1)
    for _ in range(n):
        w.write(rng.integers(0, 255, (240, 320, 3), np.uint8))
    w.release()


@pytest.mark.parametrize("delay", [0.0, 0.2])
def test_video_real_speed_drops_frames(tmp_path, delay):
    video(tmp_path / "a.mp4")
    src = demo_count.RealTimeVideoFileSource(tmp_path / "a.mp4")
    start, seen = time.monotonic(), []
    for f in src.frames():
        seen.append(f.index)
        time.sleep(delay)
    took = time.monotonic() - start
    src.close()
    assert 1.9 <= took < 2.5
    assert len(seen) >= 55 if delay == 0 else len(seen) <= 11


def labeled(root, names, with_labels=True):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for n in names:
        cv2.imwrite(str(root / "images" / f"{n}.jpg"), IMG[:8, :8])
        if with_labels:
            (root / "labels" / f"{n}.txt").write_text("0 .5 .5 .1 .1\n")


def test_label_studio_prefix_no_leak(tmp_path):
    names = [f"{i:08x}-box_{i % 4}_count5_f{i:06d}" for i in range(40)]
    labeled(tmp_path / "in", names)
    assert split_dataset.main([str(tmp_path / "in"), "-o", str(tmp_path / "out")]) == 0
    seen = {}
    for p in (tmp_path / "out" / "images").rglob("*.jpg"):
        seen.setdefault(p.stem.split("-")[1].rsplit("_", 1)[0], set()).add(p.parent.name)
    assert len(seen) == 4 and all(len(v) == 1 for v in seen.values())
    # second run without --overwrite must refuse
    assert split_dataset.main([str(tmp_path / "in"), "-o", str(tmp_path / "out")]) == 1


def test_no_label_at_all_is_an_error(tmp_path):
    labeled(tmp_path / "in", ["a_f000001", "b_f000001", "c_f000001"], with_labels=False)
    assert split_dataset.main([str(tmp_path / "in"), "-o", str(tmp_path / "out")]) == 1


def test_overwrite_onto_input_keeps_hand_labels(tmp_path):
    labeled(tmp_path / "in", ["a_f000001", "b_f000001", "c_f000001"])
    split_dataset.main([str(tmp_path / "in"), "-o", str(tmp_path / "in"), "--overwrite"])
    assert len(list((tmp_path / "in").rglob("*.jpg"))) >= 3


def test_extract_and_train_overwrite_protection(tmp_path):
    video(tmp_path / "v.mp4", 20)
    args = [str(tmp_path / "v.mp4"), "-o", str(tmp_path / "f"), "--total", "2"]
    assert extract_frames.main(args) == 0
    assert extract_frames.main(args) == 1
    (tmp_path / "d.yaml").write_text("train: a\nval: b\nnames: [lid]\n")
    (tmp_path / "m.pt").write_bytes(b"keep")
    assert train_lids.main(["--data", str(tmp_path / "d.yaml"), "--output", str(tmp_path / "m.pt")]) == 1
    assert (tmp_path / "m.pt").read_bytes() == b"keep"
