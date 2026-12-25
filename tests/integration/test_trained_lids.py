"""The trained lid model. It is not in Git, so the tests that need it are skipped where it is missing."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_circle_lids import FULL, seen

from capqc import trained_lids
from capqc.config import load_config
from capqc.contracts import Frame, Status
from capqc.lid_counter import LidCounter

cfg = load_config()
needs_model = pytest.mark.skipif(not Path(cfg["lids"]["model"]).is_file(), reason="models/lids.pt is not on this Mac")


def count(image):
    counter, result = LidCounter(cfg, trained_lids.TrainedLids(cfg)), None
    for i in range(cfg["lids"]["frames"]):
        result = counter.update(Frame(image, i, i / 30)) or result
    return result


@needs_model
def test_full_box_is_green():
    result = count(seen(FULL))
    assert (result.status, result.count) == (Status.GREEN, 50)


@needs_model
@pytest.mark.parametrize("cap", [False, True])
def test_hole_is_not_green_even_with_a_plain_cap_in_it(cap):
    image = FULL.copy()
    cv2.circle(image, (494, 610), 51, (22, 30, 42), -1)
    if cap:
        cv2.circle(image, (494, 610), 45, (225, 228, 230), -1, cv2.LINE_AA)
    assert count(seen(image)).status is not Status.GREEN


def test_plain_disc_is_dropped_and_marked_tops_stay(monkeypatch):
    image = np.full((200, 700, 3), 220, np.uint8)
    lids = [("lid", 100.0 * i, 100.0, 40.0, .9) for i in range(1, 7)]
    for _, x, y, *_ in lids[:5]:
        cv2.circle(image, (int(x), int(y)), 8, (20, 20, 20), -1)

    class Model:
        names = {"lid", "empty_slot"}

        def __init__(self, *_):
            pass

        def detect(self, _):
            return lids

    monkeypatch.setattr(trained_lids, "YoloLidDetector", Model)
    assert trained_lids.TrainedLids(cfg).detect(image) == lids[:5]
