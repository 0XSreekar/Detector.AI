"""The detector alone, on the real photo of a full box. Holes and glare are painted in."""
import cv2
import numpy as np
import pytest

from capqc.circle_lids import CircleLidDetector
from capqc.config import ROOT

FULL = cv2.imread(str(ROOT / "samples" / "box_full_50.jpg"))
FLOOR = (58, 75, 101)  # colour of the box floor
HOLE = (494, 610)


def holed():
    image = FULL.copy()
    cv2.circle(image, HOLE, 51, FLOOR, -1)
    return image


def names_near_hole(image):
    found = CircleLidDetector().detect(image)
    return [name for name, x, y, *_ in found if np.hypot(x - HOLE[0], y - HOLE[1]) < 30]


def test_names():
    assert set(CircleLidDetector().names) == {"lid", "empty_slot"}


def test_full_photo_has_50_lids():
    assert [d[0] for d in CircleLidDetector().detect(FULL)] == ["lid"] * 50


def test_hole_is_an_empty_slot():
    assert names_near_hole(holed()) == ["empty_slot"]


@pytest.mark.parametrize("sigma,peak", [(30, 250), (40, 180)])
def test_glare_on_a_hole_is_not_a_lid(sigma, peak):
    image = holed()
    y, x = np.mgrid[:image.shape[0], :image.shape[1]]
    glare = peak * np.exp(-((x - HOLE[0]) ** 2 + (y - HOLE[1]) ** 2) / (2 * sigma ** 2))
    assert "lid" not in names_near_hole(np.clip(image + glare[..., None], 0, 255).astype(np.uint8))


def test_plain_white_cap_in_a_hole_is_not_a_lid():
    image = holed()
    for radius, value in ((47, 215), (40, 235), (30, 200), (14, 230)):
        cv2.circle(image, HOLE, radius, (value,) * 3, -1, cv2.LINE_AA)
    assert "lid" not in names_near_hole(image)


def test_empty_picture():
    assert CircleLidDetector().detect(np.zeros((1080, 1920, 3), np.uint8)) == []
