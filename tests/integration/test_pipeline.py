"""The joined app with fake readers: every case of the decision table."""
import cv2
import numpy as np
import pytest
from helpers import NO_STICKER, cap, count, full, label
from test_scene import BROWN, WHITE, belt, box

from capqc.config import load_config
from capqc.contracts import AppState, Frame, Status
from capqc.main import Pipeline, add_inset

G, R, A = Status.GREEN, Status.RED, Status.AMBER


class Fake:
    """Gives its queued results, one for each frame it is shown."""

    def __init__(self):
        self.queue, self.resets = [], 0

    def update(self, frame):
        return self.queue.pop(0) if self.queue else None

    def overlays(self):
        return []

    def reset(self):
        self.resets += 1

    def finish(self):
        return self.last

    last = None  # the answer when the item leaves before `update` gave one


class Line:
    def __init__(self, counter=True):
        self.caps, self.lids, self.sticker = Fake(), Fake(), Fake()
        self.state = AppState()
        self.pipe = Pipeline(load_config(), self.state, self.caps, self.lids if counter else None, self.sticker,
                             alarm=lambda: self.alarms.append(self.index))
        self.index, self.alarms = 0, []

    def show(self, image, times=8):
        for _ in range(times):
            self.pipe.step(Frame(image, self.index, self.index / 30))
            self.index += 1

    def box(self, caps, counted, sticker):
        self.caps.queue = [full(caps)]
        self.show(belt())
        self.lids.queue = [counted]
        self.show(box(BROWN))
        self.show(belt())
        self.sticker.queue = [sticker]
        self.show(box(WHITE))
        self.show(belt())
        return self.state.snapshot()


@pytest.mark.parametrize("caps,counted,sticker,expected", [
    ([cap()] * 2, count(), label(), G),
    ([cap()], count(49), label(), R),
    ([cap()], count(49, A, "Move the wires", hidden=[(0, 0)]), label(), A),
    ([cap(), cap("2.00")], count(), label(), R),
    ([cap()], count(), label("2.00"), R),
    ([cap()], count(), label("2.50", 40), R),
    ([cap()], count(), NO_STICKER, R),
    ([cap(), cap(None, A, "Print unclear")], count(), label(), A),
])
def test_table(caps, counted, sticker, expected):
    line = Line()
    assert line.box(caps, counted, sticker)["verdict"]["status"] == expected.value
    assert len(line.state.log()) == 1 and line.alarms == []


def test_two_boxes_in_a_row():
    line = Line()
    line.box([cap("2.50")], count(), label("2.50"))
    line.box([cap("4.00")], count(), label("4.00"))
    assert [(v["status"], v["rating"]) for v in line.state.log()] == [("GREEN", "4.00"), ("GREEN", "2.50")]


def test_second_box_does_not_use_the_first_count():
    line = Line()
    line.caps.queue = [[cap()]]
    line.show(belt())
    line.lids.queue = [count()]
    line.show(box(BROWN))
    line.show(belt())  # box 1 leaves without a sticker check
    line.show(box(BROWN))  # box 2, no result from the counter
    line.sticker.queue = [label()]
    line.show(box(WHITE))
    assert line.state.log() == []
    assert line.state.snapshot()["status"] != "GREEN"


def test_no_counting_model_never_ends_green():
    line = Line(counter=False)
    assert line.box([cap()], count(), label())["status"] == "AMBER"
    assert line.state.log() == []


def test_video_frame_is_a_jpeg():
    line = Line()
    line.show(belt(), 1)
    assert line.state.frame()[:2] == b"\xff\xd8"


def test_wrong_type_is_red_on_its_own_tile():
    line = Line()
    line.caps.queue = [[cap("2.50")], [cap("2.00")]]
    line.show(belt())
    shown = line.state.snapshot()["last_capacitor"]
    assert (shown["rating"], shown["status"]) == ("2.00", "RED")


def test_arriving_box_is_not_shown_to_the_capacitor_reader():
    line = Line()
    line.show(belt())
    shown = []
    line.caps.update = lambda frame: shown.append(frame.image.max()) or []
    line.show(box(WHITE))
    assert max(shown, default=0) == 0  # only the empty frames that report a lost capacitor


def test_uncounted_box_does_not_hide_a_red_capacitor():
    line = Line()
    line.caps.queue = [[cap("2.50")], [cap("2.00")]]
    line.show(belt())
    line.sticker.queue = [label()]
    line.show(box(WHITE))
    shown = line.state.snapshot()
    assert shown["status"] == "RED" and "Wrong type" in shown["message"] and "not counted" in shown["message"]


@pytest.mark.parametrize("image", [box(BROWN), box(WHITE)])
def test_old_green_leaves_when_the_next_box_comes(image):
    line = Line()
    assert line.box([cap()], count(), label())["status"] == "GREEN"
    line.show(image)
    assert line.state.snapshot()["status"] != "GREEN" and line.state.snapshot()["verdict"] is None


def test_box_is_not_green_after_the_video_stopped():
    line = Line()
    line.caps.queue = [[cap()]]
    line.show(belt())
    line.pipe.interrupted()
    snapshot = line.box([cap()], count(), label())
    assert snapshot["verdict"]["status"] == "AMBER"
    assert line.box([cap()], count(), label())["verdict"]["status"] == "GREEN"  # only that one box


def test_run_stays_red_after_a_later_good_capacitor():
    line = Line()
    line.caps.queue = [[cap("2.50")], [cap("4.00")], [cap("2.50")]]
    line.show(belt())
    shown = line.state.snapshot()
    assert shown["status"] == "RED" and "Wrong type" in shown["message"]
    assert shown["last_capacitor"]["status"] == "GREEN"


def test_unread_sticker_does_not_stay_on_reading():
    line = Line()
    line.caps.queue = [[cap()]]
    line.show(belt())
    line.lids.queue = [count()]
    line.show(box(BROWN))
    line.show(box(WHITE))
    line.show(belt())
    assert line.state.snapshot()["status"] == "AMBER"
    assert "not read" in line.state.snapshot()["message"]


@pytest.mark.parametrize("passed", [0, 1, 49])
def test_missing_capacitors_give_a_red_alert_with_one_sound(passed):
    line = Line()
    line.caps.queue = [[cap()] * passed]
    line.show(belt())
    assert line.alarms == []
    line.lids.queue = [count()]
    line.show(box(BROWN), 20)
    shown = line.state.snapshot()
    assert shown["status"] == "RED" and f"Only {passed} of 50" in shown["message"]
    assert len(line.alarms) == 1
    line.sticker.queue = [label()]
    line.show(box(WHITE))
    assert line.state.snapshot()["verdict"]["status"] == "RED" and len(line.alarms) == 1


def test_alarm_without_a_counting_model():
    line = Line(counter=False)
    line.show(belt())
    line.show(box(BROWN))
    assert line.state.snapshot()["status"] == "RED" and len(line.alarms) == 1


def test_sticker_is_judged_when_the_box_moves_on_before_it_was_read():
    line = Line()
    line.sticker.last = label(None, None, status=Status.RED, reason="Unreadable sticker")
    state = line.box([cap()] * 2, count(), None)
    assert state["verdict"]["status"] == "RED" and "sticker" in " ".join(state["verdict"]["reasons"]).lower()


def test_the_close_up_fits_a_picture_that_is_taller_than_wide():
    picture = np.zeros((400, 100, 3), np.uint8)
    add_inset(picture, np.full((50, 50, 3), 200, np.uint8), "2.50")
    assert picture[10, 60, 0] == 200
