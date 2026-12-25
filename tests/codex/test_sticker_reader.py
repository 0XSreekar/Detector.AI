from decimal import Decimal

import cv2
import numpy as np
import pytest

from capqc.contracts import Frame, Status, TextLine
from capqc.sticker_reader import StickerReader

STICKER = "sticker_2.50_qty50.jpg"


@pytest.fixture
def short_window(cfg):
    """Exercise the original decision rules without the extended retry window."""
    cfg["sticker"].pop("give_up_frames", None)


def play(reader, image, frames):
    results = [reader.update(Frame(image, i, i / 30)) for i in range(frames)]
    return [r for r in results if r is not None]


def finish_after(reader, image, frames):
    """An unresolved box leaves the view after these frames."""
    assert play(reader, image, frames) == []
    return reader.finish()


@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
@pytest.mark.parametrize("width", [640, None])
def test_real_sticker(cfg, primary, backup, sample, width, quarter_turns):
    image = sample(STICKER)
    if width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    reader = StickerReader(cfg, primary, backup)
    (result,) = play(reader, np.ascontiguousarray(np.rot90(image, quarter_turns)), cfg["sticker"]["agree"])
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


@pytest.mark.usefixtures("short_window")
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
    result = finish_after(StickerReader(cfg, primary, backup), image, cfg["sticker"]["frames"])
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
    reader = StickerReader(cfg, primary, backup)
    if text:
        result = finish_after(reader, image, cfg["sticker"]["frames"])
        assert result.status is not Status.GREEN, result
    else:
        (result,) = play(reader, image, 6)
        assert result.status is Status.GREEN, result


# Decisions, with stand-ins for the models


def test_rating_with_one_decimal_is_amber(cfg, fake, make_line):
    reader = StickerReader(cfg, fake(lines=[make_line("2.5 MFD"), make_line("QTY: 50 No's")]), fake())
    result = finish_after(reader, np.zeros((60, 100, 3), np.uint8), cfg["sticker"]["frames"])
    assert (result.status, result.rating_value, result.reason) == (Status.AMBER, None, "Rating not clear")


def test_only_the_rating_is_unreadable(cfg, fake, make_line):
    reader = StickerReader(cfg, fake(lines=[make_line("2.50 MFD"), make_line("440V, 50 Hz")]), fake())
    result = finish_after(reader, np.zeros((60, 100, 3), np.uint8), cfg["sticker"]["frames"])
    assert (result.status, result.sticker_found, result.reason) == (Status.RED, True, "Unreadable sticker")


@pytest.mark.usefixtures("short_window")
def test_doubtful_line_needs_the_backup(cfg, fake, make_line):
    lines = [make_line("2.50 MFD", 0.5), make_line("QTY: 50 No's")]
    image = np.zeros((60, 100, 3), np.uint8)
    (result,) = play(StickerReader(cfg, fake(lines=lines), fake(make_line("2.50 MFD"))), image, 6)
    assert (result.status, result.used_backup) == (Status.GREEN, True)
    for second in (None, make_line("2.00 MFD"), make_line("2.50 MFD", 0.5)):
        (result,) = play(StickerReader(cfg, fake(lines=lines), fake(second)), image, 6)
        assert result.status is Status.RED


@pytest.mark.usefixtures("short_window")
def test_frames_that_disagree_are_amber(cfg, fake, make_line):
    primary = fake()
    reader = StickerReader(cfg, primary, fake())
    results = []
    for i in range(5):
        primary.lines = [make_line("2.50 MFD" if i % 2 else "2.00 MFD"), make_line("QTY: 50 No's")]
        results.append(reader.update(Frame(np.zeros((60, 100, 3), np.uint8), i, i / 30)))
    assert results[:4] == [None] * 4
    assert (results[4].status, results[4].reason) == (Status.AMBER, "Frames disagree")


@pytest.mark.parametrize("leaving", [False, True])
@pytest.mark.parametrize("partial", [False, True])
def test_patient_deadline_and_finish(cfg, fake, make_line, leaving, partial):
    cfg["sticker"]["give_up_frames"] = 10
    primary = fake()
    reader = StickerReader(cfg, primary)
    image = np.zeros((60, 100, 3), np.uint8)
    assert not play(reader, image, 4) and reader.finish() is None
    if partial:
        primary.lines = [make_line("2.50 MFD")]
    assert not play(reader, image, 1)
    primary.lines = []
    if leaving:
        result = reader.finish()
    else:
        assert not play(reader, image, 4)
        (result,) = play(reader, image, 1)
    assert (result.status, result.sticker_found) == (Status.RED, partial)
    assert result.reason == ("Unreadable sticker" if partial else "No sticker")
    assert reader.finish() is None and not play(reader, image, 2)


def test_patience_counts_only_complete_pairs(cfg, fake, make_line):
    cfg["sticker"]["give_up_frames"] = 30
    primary = fake()
    reader = StickerReader(cfg, primary)
    image = np.zeros((60, 100, 3), np.uint8)
    assert not play(reader, image, 10)
    primary.lines = [make_line("QTY: 50")]
    assert not play(reader, image, 6)
    primary.lines.append(make_line("2.50 MFD"))
    assert not play(reader, image, 3)
    assert play(reader, image, 1)[0].status is Status.GREEN
    assert reader.finish() is None
    reader.reset()
    primary.lines[0] = make_line("QTY: 40")
    assert not play(reader, image, 3)
    primary.lines[0] = make_line("QTY: 50")
    assert not play(reader, image, 11)  # even eight votes are below 80%
    assert play(reader, image, 1)[0].quantity == 50


def test_second_cut_can_veto_but_never_replace_a_rating(cfg, fake, make_line):
    cfg["sticker"]["give_up_frames"] = 10
    image = np.zeros((60, 100, 3), np.uint8)
    primary = fake(make_line("2.30 MFD"), [make_line("2.50 MFD"), make_line("QTY: 50")])
    reader = StickerReader(cfg, primary)
    assert not play(reader, image, 2)
    primary.line = make_line("2.50 MFD")
    assert not play(reader, image, 7)
    (result,) = play(reader, image, 1)
    assert (result.status, result.rating_value) == (Status.GREEN, Decimal("2.50"))


@pytest.mark.parametrize("reverse, votes", [("2.0 MFD", 4), ("2.00 MFD", 8)])
def test_reverse_backup_disagreement_needs_a_complete_rating(cfg, fake, make_line, reverse, votes):
    image = np.zeros((60, 100, 3), np.uint8)
    image[0, 0] = 255
    good = [make_line("2.50 MFD"), make_line("QTY: 50")]
    primary = fake()
    primary.read = lambda view: good if view[0, 0, 0] else [make_line(reverse, 0.77)]
    reader = StickerReader(cfg, primary, fake(make_line("2.50 MFD")))
    assert not play(reader, image, votes - 1)
    (result,) = play(reader, image, 1)
    assert (result.status, result.rating_value) == (Status.GREEN, Decimal("2.50"))


def test_conflict_requires_double_votes_and_a_clear_reverse_view(cfg, fake, make_line):
    cfg["sticker"]["give_up_frames"] = 12
    good = [make_line("2.50 MFD"), make_line("QTY: 50")]
    other = [make_line("3.15 MFD"), good[1]]
    primary = fake()
    image = np.zeros((60, 100, 3), np.uint8)
    image[0, 0] = 255
    primary.read = lambda view: good if view[0, 0, 0] else other
    reader = StickerReader(cfg, primary)
    assert not play(reader, image, 7)
    assert reader.finish().reason == "Two different stickers"
    reader.reset()
    assert not play(reader, image, 8)  # still two stickers
    other.clear()
    assert play(reader, image, 1)[0].status is Status.GREEN
    reader.reset()
    other.append(make_line("3.15 MFD"))
    assert not play(reader, image, 4)
    other.clear()
    assert not play(reader, image, 3)
    assert play(reader, image, 1)[0].status is Status.GREEN


@pytest.mark.parametrize("turn,scale,blur", [(1, 0.56, 1), (3, 0.56, 1), (0, 0.94, 7)])
def test_small_or_moving_sticker(cfg, primary, sample, turn, scale, blur):
    photo = sample(STICKER)
    box = cv2.resize(np.rot90(photo, turn), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = np.full((2160, 3840, 3), np.median(photo[:40].reshape(-1, 3), axis=0), np.uint8)
    h, w = box.shape[:2]
    y, x = (2160 - h) // 2, (3840 - w) // 2
    image[y : y + h, x : x + w] = box
    image = cv2.blur(cv2.GaussianBlur(image, (0, 0), 0.8), (blur, 1))
    cfg["sticker"].update(agree=1, frames=1)
    reader = StickerReader(cfg, primary)
    (result,) = play(reader, image, 1)
    assert (result.status, result.rating_value, result.quantity) == (Status.GREEN, Decimal("2.50"), 50)
    assert reader.overlays()
    assert all(x <= px <= x + w and y <= py <= y + h for o in reader.overlays() for px, py in o.points)


@pytest.mark.parametrize("reading,x", [("2.30", 1199), ("2.51", 1236)])
def test_high_confidence_glare_is_not_a_vote(cfg, fake, make_line, sample, reading, x):
    image = sample(STICKER)[550:750, 1100:1900].copy()
    image[18:90, x - 1100 : x - 1090] = 235
    line = TextLine(reading + " MFD", 0.99, np.array([[19, 25], [365, 18], [367, 83], [20, 91]], np.float32))
    reader = StickerReader(cfg, fake(line, [line, make_line("QTY: 50")]))
    result = finish_after(reader, image, cfg["sticker"]["frames"])
    assert (result.status, result.rating_value) == (Status.AMBER, None)
