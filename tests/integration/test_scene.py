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
    for x in (1000, 1500):  # without print it could also be a white floor, so the belt stays empty
        assert look(box(WHITE, x=x)) in (None, Scene.EMPTY)


def test_white_floor_beside_the_belt_does_not_stop_the_reading():
    image = np.full((720, 1280, 3), (35, 30, 28), np.uint8)
    image[:, 900:] = 225
    look = SceneDetector(load_config()).look
    assert look(image) is Scene.EMPTY
    cv2.rectangle(image, (300, 300), (470, 390), (225, 225, 225), -1)
    assert look(image) is Scene.CAPACITOR


def test_scene_changes_only_after_settle_frames():
    detector = SceneDetector(load_config())
    seen = [detector.update(box(WHITE)) for _ in range(4)]
    assert seen == [Scene.EMPTY] * 3 + [Scene.CLOSED_BOX]
    detector.update(belt())
    assert detector.update(box(WHITE)) is Scene.CLOSED_BOX


@pytest.mark.parametrize("light", [0.5, 0.7, 1.2])
@pytest.mark.parametrize("name,expected", [
    ("box_full_50", Scene.OPEN_BOX), ("box_open_5", Scene.OPEN_BOX), ("belt_2.50", Scene.CAPACITOR)])
def test_photos_in_other_light(name, expected, light):
    image = np.clip(photo(f"{name}.jpg") * light, 0, 255).astype(np.uint8)
    assert SceneDetector(load_config()).look(image) is expected


def test_dim_empty_belt_is_empty():
    assert SceneDetector(load_config()).look((belt() * 0.5).astype(np.uint8)) is Scene.EMPTY


@pytest.mark.parametrize("colour", [(100, 100, 100), (130, 130, 130), (70, 72, 75), (30, 35, 45), (40, 45, 55)])
def test_empty_grey_or_brown_surface_is_empty(colour):
    side_light = np.linspace(0.65, 1, 1920)[None, :, None]
    image = np.full((1080, 1920, 3), colour, np.uint8)
    noise = np.random.default_rng(1).normal(0, 5, image.shape)
    detector = SceneDetector(load_config())
    assert detector.look(image) is Scene.EMPTY
    assert detector.look(np.clip(image * side_light + noise, 0, 255).astype(np.uint8)) is Scene.EMPTY
