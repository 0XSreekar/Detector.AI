import pytest
from helpers import NO_STICKER, cap, count, full, label

from capqc.config import load_config
from capqc.contracts import Status
from capqc.session import BoxSession

G, R, A = Status.GREEN, Status.RED, Status.AMBER
UNCLEAR = cap(None, A, "Print unclear")


def verdict(caps, counted, sticker):
    session = BoxSession(load_config())
    for read in full(caps):
        session.add_capacitor(read)
    session.add_count(counted)
    return session.add_label(sticker)


@pytest.mark.parametrize("name,caps,counted,sticker,expected,reason", [
    ("all right", [cap()] * 3, count(), label(), G, "All three"),
    ("2.5 equals 2.50", [cap()], count(), label("2.5"), G, "All three"),
    ("one missing", [cap()], count(49), label(), R, "Found 49"),
    ("one extra", [cap()], count(51), label(), R, "Found 51"),
    ("hidden slot", [cap()], count(49, A, "Move the wires"), label(), A, "Move the wires"),
    ("wrong type", [cap(), cap("2.00")], count(), label(), R, "Wrong type: 2.00"),
    ("unknown rating", [cap(), cap("2.75", R, "Unknown rating")], count(), label(), R, "Unknown rating"),
    ("sticker rating", [cap()], count(), label("2.00"), R, "Sticker says 2.00"),
    ("sticker quantity", [cap()], count(), label("2.50", 40), R, "Sticker quantity is 40"),
    ("no sticker", [cap()], count(), NO_STICKER, R, "No sticker"),
    ("unreadable sticker", [cap()], count(), label(None, 50, R, reason="Unreadable sticker"), R, "Unreadable"),
    ("sticker unsure", [cap()], count(), label(None, None, A, reason="Frames disagree"), A, "disagree"),
    ("one unclear capacitor", [cap(), UNCLEAR, cap()], count(), label(), A, "not clear"),
    ("only unclear capacitors", [UNCLEAR], count(), label(), A, "not clear"),
    ("red beats amber", [UNCLEAR], count(49), label(), R, "Found 49"),
    # broken inputs must never end Green
    ("green count of 49", [cap()], count(49, G), label(), R, "Found 49"),
    ("green sticker without rating", [cap()], count(), label(None, 50), R, ""),
    ("green sticker without quantity", [cap()], count(), label("2.50", None), R, ""),
    ("count status none", [cap()], count(50, Status.NONE), label(), A, ""),
])
def test_verdicts(name, caps, counted, sticker, expected, reason):
    result = verdict(caps, counted, sticker)
    assert result.status is expected, result.reasons
    assert reason in " ".join(result.reasons)


def test_unclear_capacitor_does_not_set_the_type():
    session = BoxSession(load_config())
    session.add_capacitor(UNCLEAR)
    assert session.run_rating is None
    assert session.add_capacitor(cap("2.00"))[0] is G
    assert session.run_rating == "2.00"


def test_two_boxes_of_different_types_are_separate():
    session = BoxSession(load_config())
    results = []
    for rating in ("2.50", "4.00"):
        for read in full([cap(rating)]):
            session.add_capacitor(read)
        session.add_count(count())
        results.append(session.add_label(label(rating)))
    assert [(v.box_id, v.status, v.rating) for v in results] == [(1, G, "2.50"), (2, G, "4.00")]


def test_old_results_are_not_used_for_the_next_box():
    session = BoxSession(load_config())
    session.add_capacitor(cap())
    assert session.add_label(label()) is None  # sticker before the count
    session.add_count(count())
    session.add_capacitor(cap())  # next box has started, old count is gone
    assert session.add_label(label()) is None


def test_unsure_count_does_not_replace_a_clear_one():
    session = BoxSession(load_config())
    session.add_capacitor(cap())
    session.add_count(count(49))
    session.add_count(count(40, A, "Move the wires"))
    assert session.count.count == 49
    session.add_count(count())  # the operator put the last one in
    assert session.count.status is G


@pytest.mark.parametrize("passed,expected", [(0, R), (1, R), (49, R), (50, G), (51, G)])
def test_fewer_than_50_capacitors_is_red(passed, expected):
    session = BoxSession(load_config())
    for _ in range(passed):
        session.add_capacitor(cap())
    assert session.capacitor_reds == ()  # more can still come
    assert session.box_arrived() is (expected is R)
    session.add_count(count())
    result = session.add_label(label())
    assert result.status is expected
    assert (f"Only {passed} of 50 capacitors were read" in result.reasons) is (expected is R)
