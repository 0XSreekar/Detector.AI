"""Sonnet: one box's count must never pass the next box."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "tests" / "integration")]

from helpers import cap, count, label  # noqa: E402
from test_pipeline import Line  # noqa: E402
from test_scene import BROWN, WHITE, belt, box  # noqa: E402

from capqc.contracts import Status  # noqa: E402


def test_count_of_an_earlier_box_does_not_pass_a_box_with_an_unclear_count():
    line = Line()
    assert line.box([cap()] * 2, count(), None)["verdict"] is None  # first box: its sticker is never read
    line.show(belt(), 30)
    # second box, no capacitor seen in between: its open box is not clear (a hidden place)
    line.lids.queue = [count(49, Status.AMBER, "Move the wires", hidden=[(0, 0)])]
    line.show(box(BROWN))
    line.show(belt())
    line.sticker.queue = [label()]
    line.show(box(WHITE))
    verdict = line.state.snapshot()["verdict"]
    assert not verdict or verdict["status"] != Status.GREEN.value, verdict
