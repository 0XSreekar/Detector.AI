"""Sonnet's false-GREEN checks of the readers: real models on damaged sample photos."""
from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from capqc.capacitor_reader import CapacitorReader  # noqa: E402
from capqc.config import load_config  # noqa: E402
from capqc.contracts import Frame, Status  # noqa: E402
from capqc.ocr_engine import BackupReader, PrimaryReader  # noqa: E402
from capqc.sticker_reader import StickerReader  # noqa: E402


@pytest.fixture(scope="module")
def readers():
    return load_config(), PrimaryReader("small"), BackupReader(), PrimaryReader("tiny")


def photo(name):
    return cv2.imread(str(ROOT / "samples" / name))


def sticker_answer(reader, image):
    """A sticker is read for as long as it is in view, then finish() gives the last answer."""
    return next((r for i in range(60) if (r := reader.update(Frame(image, i, i / 30)))), None) or reader.finish()


def test_glare_over_the_5_does_not_turn_2_50_into_a_green_2_00(readers):
    cfg, primary, backup, finder = readers
    image = photo("belt_2.50.jpg")
    y, x = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    spot = np.clip(1.4 * np.exp(-((x - 825) ** 2 + (y - 1372) ** 2) / (2 * 8.6**2)), 0, 1)[..., None]
    image = (image * (1 - spot) + 255 * spot).astype(np.uint8)
    reader = CapacitorReader(cfg, primary, backup, finder)
    results = [r for i in range(70) for r in reader.update(Frame(image, i, i / 30))]
    assert len(results) == 1
    assert not (results[0].status is Status.GREEN and results[0].rating != "2.50"), results[0]


def test_wire_over_part_of_the_sticker_rating_does_not_give_another_made_rating(readers):
    cfg, primary, backup, _ = readers
    image = photo("sticker_2.50_qty50.jpg")
    cv2.rectangle(image, (1204, 568), (1230, 640), (235, 235, 235), -1)
    reader = StickerReader(cfg, primary, backup)
    label = sticker_answer(reader, image)
    assert label is None or not (label.status is Status.GREEN and label.rating_value != Decimal("2.50")), label


def test_second_sticker_upside_down_with_another_rating_is_not_green(readers):
    cfg, primary, backup, _ = readers
    lab = photo("sticker_2.50_qty50.jpg")[540:1000, 1080:1900]
    other = lab.copy()
    paper = tuple(int(v) for v in np.median(lab[20:30, 30:400].reshape(-1, 3), 0))
    cv2.rectangle(other, (30, 30), (400, 95), paper, -1)
    cv2.putText(other, "3.15 MFD", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (20, 20, 20), 4, cv2.LINE_AA)
    image = np.full((600, 1800, 3), 120, np.uint8)
    image[60:520, 40:860] = lab
    image[60:520, 930:1750] = other[::-1, ::-1]
    reader = StickerReader(cfg, primary, backup)
    label = sticker_answer(reader, image)
    assert label is None or label.status is not Status.GREEN, label


def test_capacitor_in_dimmer_light_is_not_passed_over_in_silence(readers):
    cfg, primary, backup, finder = readers
    image = (photo("belt_2.50.jpg") * 0.65).astype(np.uint8)  # body brightness about 133, white_min_value is 150
    reader = CapacitorReader(cfg, primary, backup, finder)
    results = [r for i in range(70) for r in reader.update(Frame(image, i, i / 30))]
    assert results, "no result and no AMBER: the capacitor was not seen"


def test_one_light_bar_in_a_sticker_digit_does_not_give_another_green_rating(readers):
    cfg, primary, backup, _ = readers
    image = photo("sticker_2.50_qty50.jpg")
    paper = tuple(int(v) for v in np.median(image[560:575, 1300:1450].reshape(-1, 3), 0))
    cv2.rectangle(image, (1199, 592), (1213, 620), paper, -1)
    reader = StickerReader(cfg, primary, backup)
    label = sticker_answer(reader, image)
    assert label is None or not (label.status is Status.GREEN and label.rating_value != Decimal("2.50")), label
