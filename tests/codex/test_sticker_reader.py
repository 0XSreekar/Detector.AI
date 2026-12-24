from decimal import Decimal

import cv2
import numpy as np
import pytest

from capqc.contracts import Frame, Status
from capqc.sticker_reader import StickerReader

STICKER = "sticker_2.50_qty50.jpg"


def play(reader, image, frames):
    results = [reader.update(Frame(image, i, i / 30)) for i in range(frames)]
    return [r for r in results if r is not None]


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("width", [640, None])
def test_real_sticker(cfg, primary, backup, sample, width, quarter_turns):
    image = sample(STICKER)
    if width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    reader = StickerReader(cfg, primary, backup)
    (result,) = play(reader, np.ascontiguousarray(np.rot90(image, quarter_turns)), 6)
    assert (result.status, result.sticker_found) == (Status.GREEN, True)
    assert (result.rating_value, result.quantity) == (Decimal("2.50"), 50)
    assert result.confidence >= 0.8 and "QTY" in result.raw_text


def test_overlay_is_on_the_text_when_the_box_is_upside_down(cfg, primary, backup, sample):
    image = sample(STICKER)
    upright, turned = StickerReader(cfg, primary, backup), StickerReader(cfg, primary, backup)
    upright.update(Frame(image, 0, 0.0))
    turned.update(Frame(np.ascontiguousarray(image[::-1, ::-1]), 0, 0.0))
    size = np.array(image.shape[1::-1])
    for a, b in zip(upright.overlays(), turned.overlays(), strict=True):
        assert np.abs(size - np.mean(a.points, axis=0) - np.mean(b.points, axis=0)).max() < 15


@pytest.mark.parametrize("name", ["box_qr_end.jpg", "box_long_side_a.jpg", "box_long_side_b.jpg"])
def test_no_sticker(cfg, primary, backup, sample, name):
    reader = StickerReader(cfg, primary, backup)
    image = sample(name)
    assert play(reader, image, cfg["sticker"]["no_sticker_frames"] - 1) == []
    (result,) = play(reader, image, 1)
    assert (result.status, result.sticker_found, result.reason) == (Status.RED, False, "No sticker")


def test_covered_decimal_is_not_green(cfg, primary, backup, sample):
    image = sample(STICKER)
    cv2.rectangle(image, (1204, 568), (1230, 640), (235, 235, 235), -1)
    (result,) = play(StickerReader(cfg, primary, backup), image, 6)
    assert (result.status, result.reason) == (Status.AMBER, "Rating not clear")


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("text", ["3.15 MFD", None])
def test_second_sticker_in_any_direction(cfg, primary, backup, sample, text, quarter_turns):
    label = sample(STICKER)[540:1000, 1080:1900]
    other = label.copy()
    if text:
        paper = [int(v) for v in np.median(label[20:30, 30:400].reshape(-1, 3), axis=0)]
        cv2.rectangle(other, (30, 30), (400, 95), paper, -1)
        cv2.putText(other, text, (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (20, 20, 20), 4, cv2.LINE_AA)
    other = np.rot90(other, quarter_turns)
    image = np.full((900, 1900, 3), 120, np.uint8)
    image[40:500, 40:860] = label
    image[40 : 40 + other.shape[0], 930 : 930 + other.shape[1]] = other
    (result,) = play(StickerReader(cfg, primary, backup), image, 6)
    assert (result.status is Status.GREEN) == (text is None), result


# Decisions, with stand-ins for the models


def test_rating_with_one_decimal_is_amber(cfg, fake, make_line):
    reader = StickerReader(cfg, fake(lines=[make_line("2.5 MFD"), make_line("QTY: 50 No's")]), fake())
    (result,) = play(reader, np.zeros((60, 100, 3), np.uint8), 6)
    assert (result.status, result.rating_value, result.reason) == (Status.AMBER, None, "Rating not clear")


def test_only_the_rating_is_unreadable(cfg, fake, make_line):
    reader = StickerReader(cfg, fake(lines=[make_line("2.50 MFD"), make_line("440V, 50 Hz")]), fake())
    (result,) = play(reader, np.zeros((60, 100, 3), np.uint8), 6)
    assert (result.status, result.sticker_found, result.reason) == (Status.RED, True, "Unreadable sticker")


def test_doubtful_line_needs_the_backup(cfg, fake, make_line):
    lines = [make_line("2.50 MFD", 0.5), make_line("QTY: 50 No's")]
    image = np.zeros((60, 100, 3), np.uint8)
    (result,) = play(StickerReader(cfg, fake(lines=lines), fake(make_line("2.50 MFD"))), image, 6)
    assert (result.status, result.used_backup) == (Status.GREEN, True)
    for second in (None, make_line("2.00 MFD"), make_line("2.50 MFD", 0.5)):
        (result,) = play(StickerReader(cfg, fake(lines=lines), fake(second)), image, 6)
        assert result.status is Status.RED


def test_frames_that_disagree_are_amber(cfg, fake, make_line):
    primary = fake()
    reader = StickerReader(cfg, primary, fake())
    results = []
    for i in range(5):
        primary.lines = [make_line("2.50 MFD" if i % 2 else "2.00 MFD"), make_line("QTY: 50 No's")]
        results.append(reader.update(Frame(np.zeros((60, 100, 3), np.uint8), i, i / 30)))
    assert results[:4] == [None] * 4
    assert (results[4].status, results[4].reason) == (Status.AMBER, "Frames disagree")
