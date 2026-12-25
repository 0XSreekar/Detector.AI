from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from capqc import capacitor_reader
from capqc.capacitor_reader import CapacitorReader
from capqc.contracts import Frame, Status

BELT = ["2.00", "2.25", "2.50", "3.15", "4.00"]
CLOTH = (70, 40, 30)


@pytest.fixture
def short_window(cfg):
    """Exercise the original five-read limit even when the app allows longer reads."""
    cfg["capacitor"].pop("give_up_frames", None)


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


@pytest.mark.parametrize("rating", BELT)
@pytest.mark.parametrize("length", [290, 490])
def test_belt_at_4k(reader, sample, rating, length):
    photo = sample(f"belt_{rating}.jpg")
    scale = length / body_of(reader, photo).length
    patch = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = patch.shape[:2]
    belt = np.full((2160, 3840, 3), 30, np.uint8)
    y, x = (2160 - h) // 2, (3840 - w) // 2
    noise = np.random.default_rng(42).normal(0, 5, patch.shape).astype(np.int16)
    for noisy in (False, True):
        reader.reset()
        results = []
        # Start in weak light. Each of the four exposures must contribute a correct vote.
        for i, light in enumerate((0.45, 0.45, 0.6, 0.8, 1.0)):
            dim = cv2.convertScaleAbs(patch, alpha=light)
            belt[y : y + h, x : x + w] = cv2.add(dim, noise, dtype=cv2.CV_8U) if noisy else dim
            results += reader.update(Frame(belt, i, i / 60))
            assert len(reader._tracks) == 1 and not reader._tracks[0].missed, (light, noisy)
        assert [(r.status, r.rating, r.votes) for r in results] == [(Status.GREEN, rating, 4)], noisy


def test_live_views_at_4k(reader, sample):
    def view(name):
        crop = cv2.resize(sample(name), None, fx=3, fy=3)
        image = np.full((2160, 3840, 3), (180, 196, 215), np.uint8)  # warm grey floor
        image[:, : crop.shape[1]] = crop
        return image

    (body,) = reader._find(view("box_on_cloth.jpg"))
    assert not body.touching and np.linalg.norm(body.center - (1008, 996)) < 30
    cloth = view("cloth_with_flowers.jpg")
    assert reader._find(cloth) == []
    assert play(reader, [cloth] * 7) == []


def test_noisy_empty_belts_and_border_clutter(reader):
    noise = np.random.default_rng(7).normal(0, 10, (720, 1280, 3)).astype(np.int16)
    for level in (30, 90, 130):
        assert reader._find(np.clip(level + noise, 0, 255).astype(np.uint8)) == []
    image = np.full(noise.shape, 32, np.uint8)
    image[:300, :550] = 220  # box
    image[:, -180:] = 190  # tiles
    for x in range(600, 900, 35):
        for y in range(300, 470, 35):
            cv2.circle(image, (x, y), 15, (220, 220, 220), -1)
    assert reader._find(image) == []
    assert play(reader, [image] * 7) == []


def test_half_shade_and_cut_gain(reader):
    image = np.full((720, 1280, 3), 40, np.uint8)
    image[300:440, 400:550] = 210
    image[300:440, 550:700] = 95
    (body,) = reader._find(image)
    assert not body.touching and body.length == pytest.approx(300, abs=5)
    image[300:440, 400:550] = 125
    cut = reader._cut(image, body, body.angle)
    assert 200 < cut.max() < 250
    assert image.max() == 125


def test_printed_body_half_in_shade(reader, sample):
    image = on_belt(reader, sample("belt_3.15.jpg"), [(1500, 970, 0)], size=290, canvas=(2160, 3840))
    right = image[880:1060, 1500:1660]
    right[:] = cv2.convertScaleAbs(right, alpha=0.45)
    (body,) = reader._find(image)
    assert not body.touching and body.length == pytest.approx(290, abs=10)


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


@pytest.mark.usefixtures("short_window")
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


@pytest.mark.usefixtures("short_window")
@pytest.mark.parametrize("sigma", [5, 8.6, 14, 25])
def test_glare_on_the_5_is_never_another_rating(reader, sample, sigma):
    (result,) = play(reader, [with_spot(sample("belt_2.50.jpg"), 825, 1372, sigma)] * 6)
    assert result.rating in (None, "2.50")
    if sigma == 8.6:  # both models read 2.00 here
        assert (result.status, result.reason) == (Status.AMBER, "Rating is damaged, covered or not ours")


@pytest.mark.usefixtures("short_window")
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
def decide(cfg, short_window, fake, make_line, sample, monkeypatch):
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


# Longer reads and the trained helper


@pytest.fixture
def plain():
    image = np.full((500, 800, 3), CLOTH, np.uint8)
    cv2.rectangle(image, (250, 180), (550, 320), (240, 240, 240), -1)
    cv2.circle(image, (300, 250), 15, CLOTH, -1)  # tells the two headings apart
    return image


@pytest.mark.usefixtures("short_window")
@pytest.mark.parametrize("limit", [None, 15])
def test_blank_stops_at_the_read_limit(cfg, fake, plain, limit):
    if limit is not None:
        cfg["capacitor"]["give_up_frames"] = limit
    primary = fake()
    primary.read = Mock(return_value=[])
    finder = fake()
    finder.read = Mock(return_value=[])
    reader = CapacitorReader(cfg, primary, fake(), finder)
    (result,) = play(reader, [plain] * 22)
    assert (result.status, result.frames, result.reason) == (Status.AMBER, limit or 5, "Print not visible")
    assert finder.read.call_count == 2 * result.frames
    assert primary.read.call_count <= result.frames // 3


def test_two_unreadable_capacitors_share_the_search(cfg, fake, plain):
    cfg["capacitor"]["give_up_frames"] = 30
    reader = CapacitorReader(cfg, fake(), fake(), fake())
    pair = np.vstack([plain, plain])
    empty = np.full_like(pair, CLOTH)
    results = play(reader, [pair] * 11 + [empty] * cfg["capacitor"]["lost_after_frames"])
    assert [(r.status, r.frames) for r in results] == [(Status.AMBER, 5)] * 2


@pytest.mark.parametrize("rating, status", [("2.50", Status.GREEN), ("3.50", Status.RED)])
def test_first_ten_reads_are_blurred(cfg, fake, make_line, monkeypatch, plain, rating, status):
    cfg["capacitor"]["give_up_frames"] = 14
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)
    finder = fake()
    finder.read = Mock(side_effect=[[]] * 20 + [[make_line("+/-5%")]])  # two headings until print appears
    primary = fake(make_line(f"{rating} MFD"))
    reader = CapacitorReader(cfg, primary, fake(), finder)
    (result,) = play(reader, [plain] * 25)
    assert (result.status, result.rating, result.frames, result.votes) == (status, rating, 14, 4)
    assert primary.calls == 4


def test_leaves_with_last_useful_doubt(cfg, fake, make_line, plain):
    cfg["capacitor"]["give_up_frames"] = 30
    finder = fake()
    finder.read = Mock(side_effect=[[make_line("+/-5%")]] + [[]] * 15)
    reader = CapacitorReader(cfg, fake(make_line("250 MFD")), fake(), finder)
    empty = np.full_like(plain, CLOTH)
    assert play(reader, [plain] * 9 + [empty] * (cfg["capacitor"]["lost_after_frames"] - 1)) == []
    (result,) = play(reader, [empty] * 3)
    assert (result.status, result.frames, result.reason) == (Status.AMBER, 8, "Decimal point unclear")


@pytest.mark.parametrize("patient, frames", [(False, 4), (True, 5)])
def test_four_fifths_of_non_empty_votes(decide, cfg, patient, frames):
    cfg["capacitor"]["agree"] = 3
    if patient:
        cfg["capacitor"]["give_up_frames"] = 20
    result, _ = decide(["2.00 MFD"] + ["2.50 MFD"] * 4, "2.50 MFD")
    assert (result.status, result.rating, result.frames, result.votes) == (Status.GREEN, "2.50", frames, frames - 1)


@pytest.mark.parametrize("doubt", [capacitor_reader.DISAGREE, capacitor_reader.DAMAGED])
@pytest.mark.parametrize("limit", [8, 12])
def test_contradiction_blocks_helper_and_doubles_votes(cfg, fake, make_line, plain, monkeypatch, doubt, limit):
    cfg["capacitor"]["give_up_frames"] = limit
    damaged = doubt == capacitor_reader.DAMAGED
    ink = Mock(side_effect=[not damaged] + [True] * 8)
    monkeypatch.setattr(capacitor_reader, "_ink_fits", ink)
    first = make_line("2.50 MFD", 0.99 if damaged else 0.5)
    primary = fake(lambda call: first if call == 1 else make_line("2.50 MFD"))
    net = Mock(spec=[], side_effect=AssertionError("helper called on a contradiction or a good read"))
    reader = CapacitorReader(cfg, primary, fake(make_line("2.00 MFD")), fake(lines=[make_line("5%")]), net)
    (result,) = play(reader, [plain] * 15)
    if limit == 8:
        assert (result.status, result.reason, result.votes) == (Status.AMBER, doubt, 7)
    else:
        assert (result.status, result.rating, result.frames, result.votes) == (Status.GREEN, "2.50", 9, 8)


def test_helper_alone_needs_twice_the_votes(cfg, fake, plain):
    cfg["capacitor"]["give_up_frames"] = 20
    net = Mock(spec=[], side_effect=[("2.50", 0.92), None] * 8)
    reader = CapacitorReader(cfg, fake(), fake(), fake(), rating_net=net)
    (result,) = play(reader, [plain] * 20)
    assert (result.status, result.rating, result.frames, result.votes) == (Status.GREEN, "2.50", 8, 8)
    assert result.used_backup and result.confidence == 0.92
    first, second = [call.args[0] for call in net.call_args_list[:2]]
    assert first.shape[1:] == (cfg["capacitor"]["read_length_px"], 3)
    assert not np.array_equal(first, second)


@pytest.mark.usefixtures("short_window")
def test_helper_respects_short_window_and_configured_ratings(cfg, fake, plain):
    cfg["capacitor"]["ratings"] = ["2.00"]
    for rating, votes in [("2.00", 5), ("2.50", 0)]:
        net = Mock(spec=[], side_effect=[(rating, 0.99), None] * 5)
        reader = CapacitorReader(cfg, fake(), fake(), fake(), net)
        (result,) = play(reader, [plain] * 10)
        assert (result.status, result.frames, result.votes) == (Status.AMBER, 5, votes)


@pytest.mark.parametrize(
    "answer, other, reason",
    [
        ("2.50", ("2.50", 0.99), "Print not visible"),
        ("2.50", ("2.00", 0.99), "Print not visible"),
        ("3.50", None, "Unknown rating, look again"),
    ],
)
def test_two_headings_or_unknown_helper_rating_never_vote(cfg, fake, plain, answer, other, reason):
    cfg["capacitor"]["give_up_frames"] = 10
    net = Mock(spec=[], side_effect=[(answer, 0.99), other] * 10)
    reader = CapacitorReader(cfg, fake(), fake(), fake(), net)
    (result,) = play(reader, [plain] * 15)
    assert (result.status, result.rating, result.votes, result.reason) == (Status.AMBER, None, 0, reason)
    assert net.call_count == 20


@pytest.mark.parametrize("answer, status, votes", [("2.50", Status.GREEN, 4), ("2.00", Status.AMBER, 1)])
def test_helper_with_known_heading(cfg, fake, make_line, monkeypatch, plain, answer, status, votes):
    cfg["capacitor"]["give_up_frames"] = 10
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)
    primary = fake(lambda call: make_line("2.50 MFD") if call == 1 else None)
    net = Mock(spec=[], return_value=(answer, 0.95))
    reader = CapacitorReader(cfg, primary, fake(), fake(lines=[make_line("5%")]), net)
    (result,) = play(reader, [plain] * 14)
    assert (result.status, result.votes, result.used_backup) == (status, votes, True)
    assert net.call_count == result.frames - 1
    if status is Status.AMBER:
        assert result.reason == capacitor_reader.DISAGREE


def test_touching_keeps_the_old_limit_and_skips_helper(cfg, fake, plain):
    cfg["capacitor"]["give_up_frames"] = 30
    net = Mock(spec=[], side_effect=AssertionError("helper called on touching capacitors"))
    reader = CapacitorReader(cfg, fake(), fake(), fake(), net)
    pair = on_belt(reader, plain, TOUCHING["side by side"])
    (result,) = play(reader, [pair] * 10)
    assert (result.status, result.frames, result.reason) == (Status.AMBER, 5, capacitor_reader.TOUCHING)


ZONE = (0.2, 0.2, 0.8, 0.6)


def with_find(upright=0.95, other=0.1, left=True, answer=None):
    """A trained reader that takes the cut with the dark spot on the left (or on the right) as upright."""

    def find(cut):
        half = cut.shape[1] // 2
        return (upright if (cut[:, :half].mean() < cut[:, half:].mean()) == left else other), ZONE

    net = Mock(spec=["__call__", "find"], return_value=answer)
    net.find = Mock(side_effect=find)
    return net


@pytest.mark.parametrize("left", [True, False])
def test_find_reads_its_zone_without_the_slow_search(cfg, fake, make_line, plain, monkeypatch, left):
    spots = []
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda cut, zone, rating: spots.append((cut, zone)) or True)
    finder = fake()
    finder.read = Mock(return_value=[make_line("450V +/-5%")])
    net = with_find(left=left)
    reader = CapacitorReader(cfg, fake(make_line("2.50 MFD")), fake(), finder, net)
    (result,) = play(reader, [plain] * 8)
    assert (result.status, result.rating, result.votes, result.frames) == (Status.GREEN, "2.50", 4, 4)
    cut, zone = spots[0]
    assert zone == ZONE and (cut[:, :480].mean() < cut[:, 480:].mean()) == left
    assert finder.read.call_count == 1 and result.details.voltage  # filled once, after the rating
    net.assert_not_called()


@pytest.mark.usefixtures("short_window")
def test_find_sure_but_unread_asks_the_trained_reader_for_that_heading_only(cfg, fake, plain):
    finder = fake()
    finder.read = Mock(return_value=[])
    net = with_find(answer=("2.50", 0.95))
    reader = CapacitorReader(cfg, fake(), fake(), finder, net)
    (result,) = play(reader, [plain] * 8)
    assert result.status is Status.AMBER  # alone it needs twice the votes
    assert net.call_count == result.frames == 5
    assert finder.read.call_count == 5  # two searches of both headings in 5 pictures, and the details


@pytest.mark.parametrize("upright, other", [(0.7, 0.1), (0.95, 0.6)])
def test_find_not_sure_searches_every_third_picture(cfg, fake, plain, upright, other):
    finder = fake()
    finder.read = Mock(return_value=[])
    reader = CapacitorReader(cfg, fake(), fake(), finder, with_find(upright, other))
    assert not play(reader, [plain] * 8)  # searched on pictures 2, 5 and 8, so 3 votes of 5
    assert finder.read.call_count == 6 and len(reader._tracks[0].votes) == 3


@pytest.mark.parametrize("trained", [None, ("2.50", 0.95), ("2.00", 0.95)])
def test_find_zone_unread_lets_the_old_search_read(cfg, fake, make_line, plain, monkeypatch, trained):
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *args: True)
    primary = fake(lambda call: None if call == 1 else make_line("2.50 MFD"))
    reader = CapacitorReader(cfg, primary, fake(), fake(lines=[make_line("5%")]), with_find(answer=trained))
    play(reader, [plain] * 2)  # the first picture only shows where it is
    ((rating, _),) = reader._tracks[0].votes
    if trained == ("2.00", 0.95):
        track = reader._tracks[0]
        assert (rating, track.doubt, track.zone, track.normal_ratings) == (None, capacitor_reader.DISAGREE, None, set())
    else:
        assert rating == "2.50" and reader._tracks[0].normal_ratings == {"2.50"}


@pytest.mark.usefixtures("short_window")
def test_contradiction_at_the_find_zone_skips_the_old_search(cfg, fake, make_line, plain, monkeypatch):
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *args: False)
    finder = fake()
    finder.read = Mock(return_value=[])
    net = with_find(answer=("2.50", 0.95))
    reader = CapacitorReader(cfg, fake(make_line("2.50 MFD")), fake(), finder, net)
    (result,) = play(reader, [plain] * 8)
    assert (result.status, result.reason) == (Status.AMBER, capacitor_reader.DAMAGED)
    finder.read.assert_not_called()
    net.assert_not_called()


# Moving labels. The network is fake, but the accumulation of probabilities is real.


def digits(rating="2.50", weakest=0.95):
    # Clear digits reach the certainty thresholds before the minimum picture counts.
    scores = np.array([0.95, weakest, 0.95])
    probabilities = np.repeat(((1 - scores) / 10)[:, None], 11, axis=1)
    probabilities[range(3), [int(rating[0]), int(rating[2]), int(rating[3])]] = scores
    return probabilities


def with_look(*pictures, **options):
    net = with_find(**options)
    net.look = Mock(side_effect=[(0.95, picture) for picture in pictures])
    return net


@pytest.fixture
def moving(cfg, fake, plain, monkeypatch):
    """Reuse the stationary outline while varying only the two readers' answers."""
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: False)

    def run(net, primary=None, backup=None, finder=None):
        reader = CapacitorReader(cfg, fake(primary), fake(backup), finder or fake(), net)
        reader._find = Mock(return_value=reader._find(plain))
        return reader

    return run


def test_one_look_per_track_and_picture_even_without_text(cfg, fake, plain):
    pair = np.vstack([plain, plain])
    net = with_look(*([digits("2.50"), digits("3.15")] * 10), left=False)
    finder = fake()
    finder.read = Mock(return_value=[])
    reader = CapacitorReader(cfg, fake(), fake(), finder, net)
    results = play(reader, [pair] * 12)
    assert [(r.status, r.rating, r.votes) for r in results] == [(Status.GREEN, "2.50", 10), (Status.GREEN, "3.15", 10)]
    assert net.find.call_count == 4 and net.look.call_count == reader._primary.calls == 20
    assert all(cut[:, :480].mean() > cut[:, 480:].mean() for (cut,), _ in net.look.call_args_list)
    assert finder.read.call_count == 2  # one final details pass per capacitor
    net.assert_not_called()


def test_unsure_heading_waits_for_the_mark_before_adding_pictures(moving, plain, fake, make_line):
    net = with_look(*[digits()] * 10, upright=0.7)
    finder = fake()
    finder.read = Mock(side_effect=[[], [], [], [], [make_line("450V +/-5%")]])
    reader = moving(net, finder=finder)
    assert play(reader, [plain] * 7) == []  # two searches, on pictures 2 and 5
    assert finder.read.call_count == 4 and not net.look.called and not net.called
    (result,) = play(reader, [plain] * 10)
    assert (result.rating, result.votes, result.frames) == ("2.50", 10, 12)
    assert result.details.voltage and finder.read.call_count == 5


@pytest.mark.parametrize("weakest, pictures", [(0.95, 10), (0.8, 11)])
def test_unreadable_heading_retries_every_five_and_only_flips_on_a_clear_win(moving, plain, weakest, pictures):
    covered = np.zeros((3, 11))
    covered[:, 10] = 1
    net = with_look(*[covered] * 10, *[digits(weakest=weakest)] * pictures)
    reader = moving(net)
    assert not play(reader, [plain] * 6)
    track = reader._tracks[0]
    original = track.evidence
    assert net.find.call_count == 2 and original.answer()[0] is None
    zone = (0.1, 0.1, 0.7, 0.5)
    net.find.side_effect = [(0.6, ZONE), (0.95, zone), (0.5, ZONE), (0.8, zone)]
    assert not play(reader, [plain] * 5)
    assert net.find.call_count == 4 and original.pictures == 10
    # Even the weaker digits are readable by picture five, so keep the corrected heading.
    assert not play(reader, [plain] * 5)
    rating, certainty = track.evidence.answer()
    assert rating == "2.50" and certainty >= 0.9
    (result,) = play(reader, [plain] * (pictures - 5))
    assert (result.status, result.rating, result.frames, result.votes) == (Status.GREEN, "2.50", 10 + pictures, pictures)
    assert track.evidence is not original and track.zone == zone
    assert net.find.call_count == 6 and net.look.call_count == 10 + pictures
    cut = net.look.call_args.args[0]
    assert cut[:, :480].mean() > cut[:, 480:].mean()


@pytest.mark.parametrize("normal", [False, True])
def test_heading_retry_needs_five_consecutive_doubts_and_no_vote(moving, plain, make_line, normal):
    net = with_look(*[digits()] * 11)
    reader = moving(net, lambda call: make_line("2.50 MFD") if normal and call == 1 else None)
    play(reader, [plain])
    evidence = reader._tracks[0].evidence
    evidence.answer = lambda confirmed=False: ("2.50", 0.9 if evidence.pictures == 5 else 0.899)
    assert not play(reader, [plain] * 10)
    assert net.find.call_count == 2
    assert not play(reader, [plain])
    assert net.find.call_count == (2 if normal else 4)


@pytest.mark.parametrize("votes, pictures", [(4, 4), (0, 10), (1, 6)])
def test_green_fills_only_print_details_once_on_last_cut(moving, plain, fake, make_line, votes, pictures):
    later = digits()
    if votes == 1:  # "covered" wins over the middle digit without confirmation
        later[1] = 0
        later[1, [5, 10]] = (0.04, 0.96)
    net = with_look(digits(), *[later] * (pictures - 1))
    finder = fake()
    finder.read = Mock(return_value=[make_line("4.00 MFD 450V ±5% 01.2027")])
    reader = moving(net, lambda call: make_line("2.50 MFD") if call <= votes else None, finder=finder)
    assert not play(reader, [plain] * pictures)
    finder.read.assert_not_called()
    (result,) = play(reader, [plain] * 3)
    assert finder.read.call_count == 1 and finder.read.call_args.args[0] is net.look.call_args.args[0]
    assert (result.status, result.rating, result.votes) == (Status.GREEN, "2.50", pictures)
    if votes == 1:
        assert reader._tracks[0].evidence.answer()[0] is None
    details = result.details
    assert details.rating == ("2.50" if votes else None)
    assert (details.voltage, details.tolerance, details.date) == ("450V", "±5%", "01.2027")


@pytest.mark.parametrize("backup", [False, True])
def test_same_picture_agreement_and_damage_is_only_a_doubt(moving, cfg, plain, make_line, backup):
    cfg["capacitor"]["give_up_frames"] = 6
    line = make_line("2.50 MFD", 0.8)
    net = with_look(digits(weakest=0.49), *[digits(weakest=0.5)] * 4)
    reader = moving(net, make_line("2.50 MFD", 0.79) if backup else line, line)
    (result,) = play(reader, [plain] * 7)
    assert (result.status, result.rating, result.votes, result.frames) == (Status.GREEN, "2.50", 4, 5)
    assert result.confidence == 0.8 and result.used_backup == backup
    assert reader._tracks[0].last_doubt == capacitor_reader.DAMAGED


def test_a_weak_text_line_or_unreadable_digit_cannot_confirm_a_vote(moving, plain, make_line):
    unreadable = digits()
    unreadable[1, [5, 10]] = unreadable[1, [10, 5]]
    reader = moving(with_look(digits(), unreadable), lambda call: make_line("2.50 MFD", 0.79 if call == 1 else 0.99))
    assert not play(reader, [plain] * 3)
    track = reader._tracks[0]
    assert track.votes == [(None, 0.0)] * 2 and not track.contradiction
    assert track.evidence.pictures == 2 and reader._backup.calls == 1


def test_sure_conflict_beats_ink_and_doubles_normal_votes(moving, plain, make_line, monkeypatch):
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)
    net = with_look(digits("2.00", 0.7), *[digits()] * 8)
    reader = moving(net, make_line("2.50 MFD"))
    (result,) = play(reader, [plain] * 10)
    assert (result.status, result.rating, result.votes, result.frames) == (Status.GREEN, "2.50", 8, 9)
    assert reader._tracks[0].votes[0][0] is None


@pytest.mark.parametrize("certainty, status", [(0.9899, Status.GREEN), (0.99, Status.AMBER)])
def test_evidence_can_veto_ink_votes(moving, cfg, plain, make_line, monkeypatch, certainty, status):
    cfg["capacitor"]["give_up_frames"] = 10
    monkeypatch.setattr(capacitor_reader, "_ink_fits", lambda *_: True)
    net = with_look(*[digits("2.00", 0.69)] * 10)
    reader = moving(net, make_line("2.50 MFD"))
    play(reader, [plain])
    reader._tracks[0].evidence.answer = Mock(return_value=("2.00", certainty))
    (result,) = play(reader, [plain] * 10)
    assert (result.status, result.votes) == (status, 4 if status is Status.GREEN else 10)


@pytest.mark.parametrize(
    "normal, conflict, minimum, threshold",
    [(False, False, 10, 0.9999), (True, False, 6, 0.995), (False, True, 20, 0.9999), (True, True, 20, 0.9999)],
)
def test_evidence_needs_both_pictures_and_certainty(moving, cfg, plain, make_line, normal, conflict, minimum, threshold):
    cfg["capacitor"]["give_up_frames"] = 25

    def text(call):
        if conflict and call == 1:
            return make_line("2.00 MFD")
        if normal and call == 2:
            return make_line("2.50 MFD")

    reader = moving(with_look(*[digits()] * (minimum + 1)), text)
    assert not play(reader, [plain] * minimum)  # one fewer read than required, despite high certainty
    evidence = reader._tracks[0].evidence
    assert evidence.answer(confirmed=normal)[1] >= threshold

    def answer(confirmed=False):
        assert not confirmed or normal
        if normal and not confirmed:
            return None, 1.0  # "covered" wins unless a normal vote supports the digits
        return "2.50", threshold - 0.00001 if evidence.pictures == minimum else threshold

    evidence.answer = answer
    (result,) = play(reader, [plain] * 2)
    assert (result.status, result.rating, result.confidence) == (Status.GREEN, "2.50", threshold)
    assert result.votes == result.frames == minimum + 1


def test_one_other_normal_vote_blocks_evidence_alone(moving, cfg, plain, make_line):
    cfg["capacitor"]["give_up_frames"] = 12
    net = with_look(digits("2.00"), *[digits()] * 11)
    reader = moving(net, lambda call: make_line("2.00 MFD") if call == 1 else None)
    (result,) = play(reader, [plain] * 13)
    assert (result.status, result.rating, result.votes) == (Status.AMBER, None, 1)


@pytest.mark.parametrize("normal", [0, 3, 4])
def test_unknown_evidence_needs_normal_votes_for_red(moving, cfg, plain, make_line, fake, normal):
    cfg["capacitor"].update(give_up_frames=12, ratings=["2.00"])
    finder = fake()
    finder.read = Mock(return_value=[])
    reader = moving(with_look(*[digits()] * 12), lambda n: make_line("2.50 MFD") if n <= normal else None, finder=finder)
    (result,) = play(reader, [plain] * 13)
    finder.read.assert_not_called()
    assert result.votes == normal
    if normal == 4:
        assert (result.status, result.rating, result.frames) == (Status.RED, "2.50", 4)
    else:
        assert (result.status, result.rating) == (Status.AMBER, None)
        if not normal:
            assert result.reason == "Unknown rating, look again"


def test_find_without_look_keeps_the_single_picture_helper(moving, cfg, plain):
    cfg["capacitor"]["give_up_frames"] = 12
    net = with_find(answer=("2.50", 0.91))
    (result,) = play(moving(net), [plain] * 13)
    assert (result.status, result.votes, result.confidence, net.call_count) == (Status.GREEN, 8, 0.91, 8)
