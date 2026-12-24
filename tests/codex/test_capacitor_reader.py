import cv2
import numpy as np
import pytest

from capqc.capacitor_reader import CapacitorReader
from capqc.contracts import Frame, Status

BELT = ["2.00", "2.25", "2.50", "3.15", "4.00"]
CLOTH = (70, 40, 30)


@pytest.fixture
def reader(cfg, primary, backup, finder):
    return CapacitorReader(cfg, primary, backup, finder)


def play(reader, images, fps=30):
    results = []
    for i, image in enumerate(images):
        results += reader.update(Frame(image, i, i / fps))
    return results


def body_of(reader, image):
    return max(reader._find(image), key=lambda body: body.length)


def on_belt(reader, image, places, size=300, canvas=(1000, 1600)):
    """The capacitor of a sample photo, cut out with some cloth, at each place (x, y, angle) on an empty belt."""
    body = body_of(reader, image)
    belt = np.full((*canvas, 3), CLOTH, np.uint8)
    for x, y, angle in places:
        turn = cv2.getRotationMatrix2D(tuple(body.center), body.angle + angle, size / body.length)
        turn[:, 2] += np.array([x, y]) - body.center
        moved = cv2.warpAffine(image, turn, canvas[::-1], flags=cv2.INTER_AREA)
        shape = cv2.boxPoints(((x, y), (size * 1.02, size * 1.02 * body.width / body.length), -angle))
        mask = cv2.fillConvexPoly(np.zeros(canvas, np.uint8), np.round(shape).astype(np.int32), 1).astype(bool)
        belt[mask] = moved[mask]
    return belt


# Real photos, real models


@pytest.mark.parametrize("length", [None, 490, 350, 250])
@pytest.mark.parametrize("rating", BELT)
def test_belt_photos(reader, sample, rating, length):
    image = sample(f"belt_{rating}.jpg")
    if length:
        scale = length / body_of(reader, image).length
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    (result,) = play(reader, [image] * 8)
    assert (result.status, result.rating) == (Status.GREEN, rating)
    assert result.votes >= 4 and result.confidence >= 0.8


@pytest.mark.parametrize("name", ["cap_2.00_a", "cap_2.50_a", "cap_2.50_b", "cap_3.15_a", "cap_4.00_a"])
def test_photos_in_a_hand(reader, sample, name):
    image = sample(f"{name}.jpg")
    (result,) = play(reader, [image] * 8)
    assert (result.status, result.rating) == (Status.GREEN, name.split("_")[1])


def test_details_of_the_print(reader, sample):
    (result,) = play(reader, [sample("belt_2.50.jpg")] * 5)
    assert (result.details.brand, result.details.date) == ("AMCAP", "01.2027")


@pytest.mark.parametrize("name", ["cap_blank_side", "cap_base", "cap_wire_end"])
def test_no_rating_is_never_green(reader, sample, name):
    results = play(reader, [sample(f"{name}.jpg")] * 8)
    assert all(r.status is Status.AMBER and r.rating is None for r in results)
    if name == "cap_blank_side":
        assert "Print not visible" in [r.reason for r in results]


@pytest.mark.parametrize("rating", ["2.00", "2.50"])
@pytest.mark.parametrize("angle", [0, 90, 180, 300])
def test_closest_pair_at_any_angle(reader, sample, rating, angle):
    image = on_belt(reader, sample(f"belt_{rating}.jpg"), [(800, 500, angle)])
    (result,) = play(reader, [image] * 5)
    assert (result.status, result.rating) == (Status.GREEN, rating)


def test_one_moving_capacitor_is_returned_once(reader, sample):
    photo = sample("belt_2.50.jpg")
    images = [on_belt(reader, photo, [(60 + 50 * i, 400 + 5 * i, 20)]) for i in range(30)]
    empty = [np.full((1000, 1600, 3), CLOTH, np.uint8)] * 12
    results = play(reader, images + empty)
    assert [(r.status, r.rating) for r in results] == [(Status.GREEN, "2.50")]


def test_fast_capacitor_is_not_lost_during_the_slow_first_read(reader, sample):
    """At 0.2 m/s a capacitor moves about 4 body lengths per second. The first read can take 0.3 s."""
    photo = sample("belt_2.00.jpg")
    results = []
    for i, now in enumerate([0, 0.033, 0.35, 0.39, 0.43, 0.47, 0.51, 0.55]):
        results += reader.update(Frame(on_belt(reader, photo, [(200 + 1200 * now, 500, 30)]), i, now))
    assert [(r.status, r.rating) for r in results] == [(Status.GREEN, "2.00")]


def test_two_side_by_side_are_returned_twice(reader, sample):
    photo = sample("belt_3.15.jpg")
    images = [on_belt(reader, photo, [(300 + 20 * i, 350, 0), (300 + 20 * i, 560, 0)]) for i in range(30)]
    results = play(reader, images)
    assert [(r.status, r.rating) for r in results] == [(Status.GREEN, "3.15")] * 2
    assert results[0].track_id != results[1].track_id


def test_reset_starts_again(reader, sample):
    image = sample("belt_2.25.jpg")
    first = play(reader, [image] * 5)
    reader.reset()
    assert reader.overlays() == []
    second = play(reader, [image] * 5)
    assert first[0].rating == second[0].rating == "2.25"
    assert first[0].track_id != second[0].track_id
    assert {o.status for o in reader.overlays()} == {Status.GREEN}


# Decisions, with stand-ins for the models


@pytest.fixture
def decide(cfg, fake, make_line, sample):
    """Shows one real photo for 6 frames with made-up reading results: text or (text, confidence).

    The first frame only starts the track, so 5 are read.
    """

    def run(first, second=None, frames=6, config=None):
        def answers(values):
            if values is None:
                return None
            values = values if isinstance(values, list) else [values] * 50

            def answer(call):
                value = values[min(call, len(values)) - 1]
                return value and make_line(*(value if isinstance(value, tuple) else (value,)))

            return answer

        backup = fake(answers(second))
        reader = CapacitorReader(config or cfg, fake(answers(first)), backup, fake(lines=[make_line("+/-5%")]))
        (result,) = play(reader, [sample("belt_2.50.jpg")] * frames)
        return result, backup.calls

    return run


def test_known_rating_does_not_need_the_backup(decide):
    result, asked = decide("2.50 MFD")
    assert (result.status, result.rating, result.votes, result.used_backup, asked) == (Status.GREEN, "2.50", 4, False, 0)


def test_unknown_rating_is_red(decide):
    result, _ = decide("3.50 MFD")
    assert (result.status, result.rating, result.reason) == (Status.RED, "3.50", "Unknown rating")


def test_missing_dot_goes_to_the_backup(decide):
    result, _ = decide("250 MFD", "2.50 MFD")
    assert (result.status, result.rating, result.used_backup) == (Status.GREEN, "2.50", True)
    result, _ = decide("250 MFD", "250 MFD")
    assert (result.status, result.rating, result.reason) == (Status.AMBER, None, "Decimal point unclear")


def test_low_confidence_goes_to_the_backup(decide):
    assert decide(("2.50 MFD", 0.5), "2.50 MFD")[0].status is Status.GREEN
    assert decide(("2.50 MFD", 0.5), ("2.50 MFD", 0.5))[0].status is Status.AMBER
    result, _ = decide(("2.50 MFD", 0.5), "2.00 MFD")
    assert (result.status, result.reason) == (Status.AMBER, "Readers disagree")


def test_frames_that_disagree_are_amber(decide):
    result, asked = decide(["2.50 MFD", "2.00 MFD"] * 3, ["2.00 MFD"] * 9)
    assert result.status is Status.AMBER and result.rating is None and asked


def test_four_of_five_is_enough_and_three_is_not(decide):
    assert decide(["2.50 MFD"] * 2 + [None] * 2 + ["2.50 MFD"] * 9)[0].votes == 4
    result, _ = decide(["2.50 MFD"] * 3 + [None] * 9)
    assert (result.status, result.votes, result.frames) == (Status.AMBER, 3, 5)


def test_too_small_is_not_read(decide, cfg):
    cfg["capacitor"]["min_length_px"] = 2000
    result, _ = decide("2.50 MFD", config=cfg)
    assert (result.status, result.reason) == (Status.AMBER, "Too small in the picture")


def test_capacitor_that_leaves_too_early_is_amber(cfg, fake, make_line, sample):
    reader = CapacitorReader(cfg, fake(make_line("2.50 MFD")), fake(), fake(lines=[make_line("+/-5%")]))
    empty = np.full((2576, 1190, 3), CLOTH, np.uint8)
    (result,) = play(reader, [sample("belt_2.50.jpg")] * 3 + [empty] * 12)
    assert (result.status, result.rating, result.frames) == (Status.AMBER, None, 2)
