import cv2
import numpy as np
import pytest

from capqc.config import ROOT, load_config
from capqc.contracts import Scene
from capqc.scene import SceneDetector

BELT, WHITE, BROWN = (75, 45, 30), (235, 235, 235), (95, 135, 175)


def belt():
    return np.full((1080, 1920, 3), BELT, np.uint8)


def box(colour, x=350, w=1200):
    image = belt()
    cv2.rectangle(image, (x, 200), (x + w, 850), colour, -1)
    return image


def photo(name):
    return cv2.imread(str(ROOT / "samples" / name))


@pytest.mark.parametrize("name", ["2.00", "2.25", "2.50", "3.15", "4.00"])
def test_capacitor_photos(name):
    assert SceneDetector(load_config()).look(photo(f"belt_{name}.jpg")) is Scene.CAPACITOR


@pytest.mark.parametrize("name", ["box_full_50.jpg", "box_open_5.jpg"])
def test_open_box_photos(name):
    assert SceneDetector(load_config()).look(photo(name)) is Scene.OPEN_BOX


def test_drawn_scenes():
    look = SceneDetector(load_config()).look
    assert look(belt()) is Scene.EMPTY
    assert look(box(BROWN)) is Scene.OPEN_BOX
    assert look(box(WHITE)) is Scene.CLOSED_BOX


def test_box_half_in_view_is_not_judged():
    look = SceneDetector(load_config()).look
    assert look(box(WHITE, x=1000)) is None
    assert look(box(WHITE, x=1500)) is None


def test_scene_changes_only_after_settle_frames():
    detector = SceneDetector(load_config())
    seen = [detector.update(box(WHITE)) for _ in range(4)]
    assert seen == [Scene.EMPTY] * 3 + [Scene.CLOSED_BOX]
    detector.update(belt())
    assert detector.update(box(WHITE)) is Scene.CLOSED_BOX
