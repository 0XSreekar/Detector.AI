"""Sonnet's checks of counting without a model, the alarm and the scene. Holes and caps are painted on the real photos."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "tests" / "integration")]

from helpers import cap, count as counted  # noqa: E402
from test_circle_lids import FIVE, FLOOR, FULL, count, seen  # noqa: E402
from test_pipeline import Line  # noqa: E402
from test_scene import BROWN, belt, box  # noqa: E402

from capqc.config import load_config  # noqa: E402
from capqc.contracts import Scene, Status  # noqa: E402
from capqc.scene import SceneDetector  # noqa: E402


def holed(x, y):
    image = FULL.copy()
    cv2.circle(image, (x, y), 51, FLOOR, -1)
    return image


@pytest.mark.parametrize("x,y", [(296, 208), (684, 206), (288, 1138), (708, 1118)])
def test_hole_at_each_corner_is_red(x, y):
    assert count(seen(holed(x, y))).status is Status.RED


@pytest.mark.parametrize("radius", [22, 50])
def test_flat_white_disc_in_a_hole_is_not_green(radius):
    image = holed(494, 610)
    cv2.circle(image, (494, 610), radius, (225, 228, 230), -1, cv2.LINE_AA)
    assert count(seen(image)).status is not Status.GREEN


def test_four_of_five_is_red():
    image = FIVE.copy()
    cv2.circle(image, (454, 1133), 71, FLOOR, -1)
    assert count(seen(image), sample=5).status is Status.RED


def test_white_cap_with_rings_in_a_hole_is_not_green():
    image = holed(494, 610)
    for radius, value in ((47, 215), (40, 235), (30, 200), (14, 230)):
        cv2.circle(image, (494, 610), radius, (value,) * 3, -1, cv2.LINE_AA)
    assert count(seen(image)).status is not Status.GREEN


def test_glare_spot_on_a_hole_is_not_green():
    image = seen(holed(704, 900))
    ys, xs = np.nonzero(cv2.absdiff(image, seen(FULL)).max(axis=2) > 60)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    glare = 250 * np.exp(-((xx - xs.mean()) ** 2 + (yy - ys.mean()) ** 2) / (2 * 60 ** 2))
    assert count(np.clip(image + glare[..., None], 0, 255).astype(np.uint8)).status is not Status.GREEN


@pytest.mark.parametrize("passed,alarms", [(0, 1), (49, 1), (50, 0), (51, 0)])
def test_alarm_once_below_fifty_and_not_again_after_a_short_flicker(passed, alarms):
    line = Line()
    line.caps.queue = [[cap() for _ in range(passed)]]
    line.show(belt())
    line.show(box(BROWN))
    line.show(belt(), 3)  # shorter than settle_frames
    line.lids.queue = [counted()]
    line.show(box(BROWN))
    assert len(line.alarms) == alarms


@pytest.mark.parametrize("colour", [(100, 100, 100), (40, 45, 55)])
def test_plain_empty_surface_is_empty(colour):
    image = np.full((1080, 1920, 3), colour, np.uint8)
    assert SceneDetector(load_config()).look(image) is Scene.EMPTY
