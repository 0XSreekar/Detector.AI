"""Counting without a trained model on the two real photos. Holes and flaps are painted in, no real ones exist."""
import cv2
import numpy as np
import pytest

from capqc.circle_lids import CircleLidDetector
from capqc.config import ROOT, load_config
from capqc.contracts import Frame, Status
from capqc.lid_counter import LidCounter

FULL = cv2.imread(str(ROOT / "samples" / "box_full_50.jpg"))
FIVE = cv2.imread(str(ROOT / "samples" / "box_open_5.jpg"))
MIDDLE, CORNER, EDGE = (594, 509), (297, 207), (697, 594)  # lid centres in the photo of the full box
FLOOR = (58, 75, 101)  # colour of the box floor in the photo with 5 capacitors


def seen(image, angle=90, light=1.0, blur=0.0):
    """The photo turned and laid in a 4K frame."""
    h, w = image.shape[:2]
    scale = 0.95 * (min(3840 / h, 2160 / w) if angle % 180 == 90 else min(3840 / w, 2160 / h))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    matrix[:, 2] += (1920 - w / 2, 1080 - h / 2)
    out = cv2.warpAffine(image, matrix, (3840, 2160), flags=cv2.INTER_CUBIC, borderValue=(38, 35, 35))
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    return np.clip(out * light, 0, 255).astype(np.uint8)


def count(image, sample=None):
    cfg = load_config()
    counter = LidCounter(cfg, CircleLidDetector(cfg["box"]["rows"], cfg["box"]["cols"]), sample=sample)
    result = None
    for i in range(cfg["lids"]["frames"]):
        result = counter.update(Frame(image, i, i / 30)) or result
    return result


@pytest.mark.parametrize("angle,light,blur", [(90, 1, 0), (270, 1, 1), (90, 0.7, 0), (270, 1.15, 0), (0, 1, 0)])
def test_full_box_is_green(angle, light, blur):
    result = count(seen(FULL, angle, light, blur))
    assert (result.status, result.count) == (Status.GREEN, 50), result.reason


@pytest.mark.parametrize("gone", [(MIDDLE,), (CORNER,), (EDGE,), (MIDDLE, CORNER)])
@pytest.mark.parametrize("angle", [90, 270])
def test_missing_capacitor_is_red(gone, angle):
    image = FULL.copy()
    for x, y in gone:
        cv2.circle(image, (x, y), 51, FLOOR, -1)
    result = count(seen(image, angle))
    assert (result.status, result.count) == (Status.RED, 50 - len(gone)), result.reason


@pytest.mark.parametrize("depth", [60, 150, 260])
def test_flap_over_the_lids_is_amber(depth):
    image = FULL.copy()
    cv2.rectangle(image, (180, 150), (247 + depth, 1200), (85, 115, 150), -1)
    assert count(seen(image)).status is Status.AMBER


@pytest.mark.parametrize("angle,light", [(90, 1), (0, 1), (270, 0.7)])
def test_five_loose_capacitors(angle, light):
    result = count(seen(FIVE, angle, light), sample=5)
    assert (result.status, result.count) == (Status.GREEN, 5), result.reason
    assert count(seen(FIVE, angle, light)).status is not Status.GREEN  # five are not a full box


def test_empty_belt_has_no_lids():
    assert CircleLidDetector().detect(np.full((2160, 3840, 3), (75, 45, 30), np.uint8)) == []
