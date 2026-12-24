import cv2
import numpy as np
import pytest

from capqc import capacitor_reader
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


TOUCHING = {  # places on the belt for capacitors 300 long and 141 wide
    "side by side": [(700, 400, 0), (700, 541, 0)],
    "side by side, moved a little": [(700, 400, 0), (800, 541, 0)],
    "side by side, moved half": [(700, 400, 0), (850, 541, 0)],
    "end to end": [(500, 400, 0), (799, 400, 0)],
    "at a corner": [(500, 400, 0), (760, 460, -40)],
    "T": [(500, 400, 0), (718, 400, 90)],
    "three": [(700, 300, 0), (700, 441, 0), (700, 582, 0)],
}


@pytest.mark.parametrize("places", TOUCHING.values(), ids=TOUCHING.keys())
@pytest.mark.parametrize("rating", ["2.50", "4.00"])
def test_touching_capacitors_are_one_amber(reader, sample, rating, places):
    photo = sample(f"belt_{rating}.jpg")
    images = [on_belt(reader, photo, [(x + 10 * i, y, a) for x, y, a in places]) for i in range(12)]
    results = play(reader, images + [np.full_like(images[0], CLOTH)] * 12)
    assert [(r.status, r.rating, r.reason) for r in results] == [(Status.AMBER, None, "Capacitors are touching")]


def test_touching_is_reported_only_after_the_usual_number_of_frames(reader, sample):
    image = on_belt(reader, sample("belt_2.50.jpg"), TOUCHING["side by side"])
    empty = np.full_like(image, CLOTH)
    assert play(reader, [image] * 5 + [empty] * 12) == []
    assert [r.frames for r in play(reader, [image] * 20)] == [5]


def test_four_in_a_row_are_amber_once_the_size_is_known(reader, sample):
    photo = sample("belt_2.50.jpg")
    assert play(reader, [on_belt(reader, photo, [(700, 500, 0)])] * 6)[0].status is Status.GREEN
    row = on_belt(reader, photo, [(700, 250 + 141 * i, 0) for i in range(4)])
    results = play(reader, [np.full_like(row, CLOTH)] * 12 + [row] * 12)
    assert [(r.status, r.reason) for r in results] == [(Status.AMBER, "Capacitors are touching")]


def test_single_capacitor_wires_and_cut_off_shapes_are_not_touching(reader, sample):
    for name in ["belt_2.00", "belt_2.25", "belt_2.50", "belt_3.15", "belt_4.00", "cap_base", "cap_wire_end", "cap_blank_side"]:
        assert not any(body.touching for body in reader._find(sample(f"{name}.jpg"))), name
    photo = sample("belt_2.50.jpg")
    for angle in range(0, 180, 15):
        (body,) = reader._find(on_belt(reader, photo, [(800, 500, angle)]))
        assert not body.touching
    for light in np.arange(0.7, 1.2, 0.02):  # in weak light the dark side of the body is not white any more
        dim = cv2.convertScaleAbs(sample("belt_2.50.jpg"), alpha=float(light))
        assert not any(body.touching for body in reader._find(dim)), light
    cut_off = on_belt(reader, photo, [(100, 400, 0), (100, 541, 0)])
    assert reader._find(cut_off) == []
    random = np.random.default_rng(0)
    for _ in range(20):  # 12 loose wires in a heap
        belt = np.full((1000, 1600, 3), CLOTH, np.uint8)
        for _ in range(12):
            path = np.array([800, 500]) + np.cumsum(random.normal(0, 30, (12, 2)), axis=0)
            cv2.polylines(belt, [path.astype(np.int32)], False, (215, 215, 215), 12, cv2.LINE_AA)
        assert not any(body.touching for body in reader._find(belt))


def test_reset_starts_again(reader, sample):
    image = sample("belt_2.25.jpg")
    first = play(reader, [image] * 5)
    reader.reset()
    assert reader.overlays() == []
    second = play(reader, [image] * 5)
    assert first[0].rating == second[0].rating == "2.25"
    assert first[0].track_id != second[0].track_id
    assert {o.status for o in reader.overlays()} == {Status.GREEN}


# Damaged print, real models


def with_spot(image, x, y, sigma, strength=1.4):
    rows, cols = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    spot = np.clip(strength * np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / (2 * sigma**2)), 0, 1)[..., None]
    return (image * (1 - spot) + 255 * spot).astype(np.uint8)


@pytest.mark.parametrize("sigma", [5, 8.6, 14, 25])
def test_glare_on_the_5_is_never_another_rating(reader, sample, sigma):
    (result,) = play(reader, [with_spot(sample("belt_2.50.jpg"), 825, 1372, sigma)] * 6)
    assert result.rating in (None, "2.50")
    if sigma == 8.6:  # both models read 2.00 here
        assert (result.status, result.reason) == (Status.AMBER, "Rating is damaged, covered or not ours")


@pytest.mark.parametrize("claim", ["2.00", "2.25", "2.90", "3.15"])
def test_text_that_does_not_fit_the_ink_does_not_vote(cfg, primary, finder, fake, make_line, sample, claim):
    class Liar:
        read = staticmethod(primary.read)

        def read_line(self, image):
            return make_line(f"{claim} MFD")

    reader = CapacitorReader(cfg, Liar(), Liar(), finder)
    (result,) = play(reader, [sample("belt_2.50.jpg")] * 6)
    assert (result.status, result.rating) == (Status.AMBER, None)


def test_printed_rating_we_do_not_make_is_red(cfg, primary, backup, finder, sample):
    """2.50 and 2.00 are taken off the list, so their real print is a clear rating that we do not make."""
    cfg["ratings"] = ["2.25", "3.15", "4.00"]
    for rating in ("2.50", "2.00"):
        reader = CapacitorReader(cfg, primary, backup, finder)
        (result,) = play(reader, [sample(f"belt_{rating}.jpg")] * 6)
        assert (result.status, result.rating, result.reason) == (Status.RED, rating, "Unknown rating")


# Decisions, with stand-ins for the models


@pytest.fixture
def decide(cfg, fake, make_line, sample, monkeypatch):
    """Shows one real photo for 6 frames with made-up reading results: text or (text, confidence).

    The first frame only starts the track, so 5 are read. The made-up text does not match the ink of the photo, so the
    ink check is off here. It has its own tests with real models.
    """
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)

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


def test_capacitor_that_leaves_too_early_is_amber(cfg, fake, make_line, sample, monkeypatch):
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)
    reader = CapacitorReader(cfg, fake(make_line("2.50 MFD")), fake(), fake(lines=[make_line("+/-5%")]))
    empty = np.full((2576, 1190, 3), CLOTH, np.uint8)
    (result,) = play(reader, [sample("belt_2.50.jpg")] * 3 + [empty] * 12)
    assert (result.status, result.rating, result.frames) == (Status.AMBER, None, 2)
