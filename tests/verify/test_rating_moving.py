"""Sonnet: a moving, blurred capacitor must be GREEN only with the rating that is on it, never with a digit hidden.

The labels are the ones models/rating_heldback.pt never saw. rating.pt is the file the app uses."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vbelt  # noqa: E402

WEIGHTS = ("rating_heldback.pt", "rating.pt")
pytestmark = pytest.mark.skipif(not all((vbelt.ROOT / "models" / w).is_file() for w in WEIGHTS),
                                reason="the rating models are not on this Mac")


def greens(gray, weights, blur):
    results = vbelt.run(gray, count=45, blur=blur, reading=vbelt.reader(weights))
    return [rating for status, rating, *_ in results if status == "GREEN"]


def hidden_last_digit(name):
    left, right = vbelt.digit_box(2)
    return vbelt.label(name, name[:4], [vbelt.paint(left, 150, right, 192)])


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("blur", [7, 9])
def test_undamaged_2_50_is_not_read_as_another_rating(weights, blur):
    assert set(greens(vbelt.label("2.50_phone_b"), weights, blur)) <= {"2.50"}


@pytest.mark.parametrize("weights", WEIGHTS)
def test_2_55_is_not_one_of_ours(weights):
    assert not greens(vbelt.label("2.50_phone_c", "2.55"), weights, 4)


@pytest.mark.parametrize("weights", WEIGHTS)
def test_2_50_with_the_last_digit_hidden_is_not_green(weights):
    assert not greens(hidden_last_digit("2.50_phone_c"), weights, 9)


@pytest.mark.parametrize("name", ["2.00_phone_a", "3.15_hand_a", "4.00_hand_a"])
def test_other_ratings_with_the_last_digit_hidden_are_not_green(name):
    assert not greens(hidden_last_digit(name), "rating_heldback.pt", 9)


@pytest.mark.parametrize("washed", ["2.80", "2.08"])
def test_a_digit_with_its_middle_washed_out_is_not_read_as_another_rating(washed):
    left, right = vbelt.digit_box(1 if washed == "2.80" else 2)
    gray = vbelt.label("2.00_phone_a", washed, [vbelt.paint(left, 168, right, 174)])
    assert not greens(gray, "rating.pt", 4)
