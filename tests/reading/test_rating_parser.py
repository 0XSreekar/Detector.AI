from decimal import Decimal

import pytest

from capqc.rating_parser import parse_capacitor, parse_sticker


@pytest.mark.parametrize(
    "text, rating, unclear",
    [
        ("2.50 MFD 440", "2.50", False),
        ("CAP 4.00 MFD 440", "4.00", False),
        ("2.25 MFD", "2.25", False),
        ("250 MFD", None, True),
        ("440 VAC", None, False),
        ("-25/85/21 50 Hz 01.2027", None, False),
        # more ways to go wrong
        ("2.00MFD440", "2.00", False),
        ("3.15 µF", "3.15", False),
        ("2,50 MFD", None, True),
        ("2 50 MFD", None, True),
        ("50 MFD", None, True),
        (".50 MFD", None, True),
        ("2.5 MFD", None, True),
        ("2.500 MFD", None, True),
        ("Z.50 MFD", None, True),
        ("2.5O MFD", None, False),
        ("2.OO MFD", None, False),
        ("2.50", None, False),
        ("2.50 440", None, False),
        ("IS:2993 P1:2024", None, False),
        ("+/-5%", None, False),
        ("CM/L:6300102616", None, False),
    ],
)
def test_capacitor_rating(make_line, text, rating, unclear):
    parsed = parse_capacitor([make_line(text, 0.9)])
    assert (parsed.rating, parsed.decimal_unclear) == (rating, unclear)
    assert parsed.confidence == (0.9 if rating else 0.0)


def test_two_different_ratings_are_unclear(make_line):
    parsed = parse_capacitor([make_line("2.00 MFD"), make_line("2.50 MFD")])
    assert parsed.rating is None and parsed.decimal_unclear


def test_capacitor_details(make_line):
    texts = ["AMCAP", "2.50 MFD 440 VAC", "+/-5%", "IS:2993 P1:2024", "-25/85/21", "50 Hz", "01.2027"]
    parsed = parse_capacitor([make_line(text) for text in texts])
    assert (parsed.brand, parsed.unit, parsed.voltage, parsed.tolerance, parsed.date) == (
        "AMCAP",
        "MFD",
        "440 VAC",
        "+/-5%",
        "01.2027",
    )


REAL = ["2.50 MFD", "±5%, 440V, 50 Hz", "PPW 440V", "CAN SIZE : 28x52", "QTY: 50 No's", "MRP : Rs 1800 /-", "MFG : JAN-27"]


@pytest.mark.parametrize(
    "texts, rating, quantity",
    [
        (["2.50 MFD", "QTY: 50 No's"], Decimal("2.50"), 50),
        (["2.5uF", "50 pcs"], Decimal("2.5"), 50),
        (["2.50 MFD", "440V, 50 Hz"], Decimal("2.50"), None),
        (["AMCAP CAPACITORS"], None, None),
        (REAL, Decimal("2.50"), 50),
        # more ways to go wrong
        ([t for t in REAL if "QTY" not in t], Decimal("2.50"), None),
        (["250 MFD", "50 NOS"], None, 50),
        (["QTY: 5O No's"], None, None),
        (["QTY: 50No’s"], None, 50),
        (["QTY 48"], None, 48),
        (["QTY: 50", "40 pcs"], None, None),
        (["2.00 MFD", "2.50 MFD"], None, None),
    ],
)
def test_sticker(make_line, texts, rating, quantity):
    parsed = parse_sticker([make_line(text) for text in texts])
    assert (parsed.rating_value, parsed.quantity) == (rating, quantity)
