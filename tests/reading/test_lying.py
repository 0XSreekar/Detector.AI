import math

import cv2
import pytest

from capqc.lying import find_lying


@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("light", [1.0, 0.7, 1.2])
def test_printed_and_blank_bodies_in_daylight(sample, scale, light):
    image = sample("box_7_standing_2_lying.jpg")
    image = cv2.resize(image, None, fx=scale, fy=scale)
    image = cv2.convertScaleAbs(image, alpha=light)
    tops = [
        (247, 240, 50), (347, 245, 50), (447, 253, 50), (548, 266, 50),
        (645, 288, 50), (385, 338, 52), (489, 347, 52),
    ]
    bodies = find_lying(image, [(x * scale, y * scale, r * scale) for x, y, r in tops])

    assert len(bodies) == 2
    expected = [(323, 512, 35), (571, 542, -35)]
    for (x, y, length, width, angle), (cx, cy, turn) in zip(sorted(bodies), expected):
        assert math.hypot(x / scale - cx, y / scale - cy) < 15
        assert abs((angle - turn + 90) % 180 - 90) < 10
        assert 1.6 < length / width < 2.4


def test_visible_sides_of_standing_bodies_are_not_counted_again(sample):
    image = sample("box_open_9_on_wood.jpg")
    centers = [
        (109, 262), (165, 260), (107, 317), (161, 316), (105, 372),
        (160, 372), (109, 428), (166, 428), (113, 482),
    ]
    assert find_lying(image, [(x, y, 28) for x, y in centers]) == []
