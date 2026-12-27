"""Sonnet's checks of orders of events in the joined app. Fake readers, drawn boxes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "tests" / "integration")]

from helpers import cap, count, label  # noqa: E402
from test_pipeline import Line  # noqa: E402
from test_scene import BROWN, WHITE, belt, box  # noqa: E402


def passed_box():
    line = Line()
    assert line.box([cap()], count(), label())["status"] == "GREEN"
    return line


def test_next_open_box_in_view_does_not_show_the_old_green():
    line = passed_box()
    line.show(box(BROWN))  # box 2, not counted yet
    assert line.state.snapshot()["status"] != "GREEN"


def test_next_closed_box_in_view_does_not_show_the_old_green():
    line = passed_box()
    line.show(box(WHITE))  # box 2, sticker not read yet
    assert line.state.snapshot()["status"] != "GREEN"


def test_green_capacitor_does_not_leave_a_green_banner_on_an_uncounted_box():
    line = Line()
    line.caps.queue = [[cap()]]
    line.show(belt())
    line.show(box(BROWN))
    assert line.state.snapshot()["status"] != "GREEN"


def test_closed_box_that_was_never_shown_open_does_not_take_the_count_before_it():
    line = Line()
    line.caps.queue = [[cap()]]
    line.show(belt())
    line.lids.queue = [count()]
    line.show(box(BROWN))  # box 1, taken away without being closed
    line.show(belt())
    line.sticker.queue = [label()]
    line.show(box(WHITE))  # box 2
    assert line.state.snapshot()["status"] != "GREEN"
