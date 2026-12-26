"""Adjusting the camera: the picture only, then a clean start."""
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from helpers import cap, count, label
from test_pipeline import Line
from test_scene import BROWN, WHITE, belt, box

from capqc import capture, main
from capqc.close_up import CloseUp, CloseUpReader, _volts
from capqc.config import load_config
from capqc.contracts import AppState, Frame, ParsedCapacitor, Status, TextLine
from capqc.loose_count import LooseCounter
from capqc.lying import find_lying
from capqc.ocr_engine import PrimaryReader
from capqc.rating_net import Evidence, _page

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


def test_nothing_is_checked_while_adjusting():
    line = Line()
    line.lids.queue = [count()]
    for index in range(20):
        line.pipe.preview(Frame(box(BROWN), index, index / 30))
    state = line.state.snapshot()
    assert (state["status"], state["scene"], state["count"], line.alarms) == ("NONE", "EMPTY", None, [])
    assert line.state.frame() and len(line.lids.queue) == 1


def test_start_after_adjusting_is_clean_when_nothing_was_read():
    line = Line()
    line.pipe.adjusted()
    assert line.state.snapshot()["message"] == "Ready"
    assert line.box([cap()], count(), label())["verdict"]["status"] == "GREEN"


def test_adjusting_in_the_middle_of_a_run_is_never_green():
    line = Line()
    line.caps.queue = [[cap()] * 50]
    line.show(belt())
    line.pipe.adjusted()
    line.lids.queue, line.sticker.queue = [count()], [label()]
    line.show(box(BROWN))
    line.show(belt())
    line.show(box(WHITE))
    assert line.state.snapshot()["verdict"]["status"] != "GREEN"


def test_zoom_change_opens_the_camera_again(monkeypatch):
    """1x first. A new zoom restarts the video, and checking begins only after Start."""
    camera, stop, zooms, seen = main.Camera(1.0), threading.Event(), [], []

    class Video:
        def frames(self):
            for index in range(9):
                if index == 2 and len(zooms) == 1:
                    camera.set(zoom=2.04)
                if index == 2 and len(zooms) == 2:
                    camera.set(adjusting=False)
                if index == 5 and len(zooms) == 2:
                    stop.set()
                yield index

        def close(self):
            pass

    class Pipe:
        def __getattr__(self, name):
            return lambda *_: seen.append(name)

    def open_source(source, cfg):
        zooms.append(cfg["capture"]["zoom"])
        return Video()

    monkeypatch.setattr(capture, "open_source", open_source)
    monkeypatch.setattr(main, "build", lambda cfg, state: Pipe())
    main.run(load_config(), AppState(), "phone", stop, camera)
    assert zooms == [1.0, 2.0]
    assert seen.count("show_all") == 2  # one for each video
    seen = [name for name in seen if name != "show_all"]
    assert seen == ["preview"] * 4 + ["adjusted"] + ["step"] * 3


def test_video_does_not_wait_for_the_counting():
    line, shown = Line(), []
    line.pipe._state.set_frame = shown.append

    class Video:
        def frames(self):
            for index in range(3):
                line.pipe._publish(Frame(box(BROWN), index, 0.0), [])  # the slow loop only leaves its marks
                yield Frame(box(BROWN), index, 0.0)

    line.pipe.show_all(Video())
    assert len(shown) == 3 and not line.pipe._smooth


def test_camera_page_calls():
    app, camera = FastAPI(), main.Camera(1.0)
    main.add_camera_routes(app, camera)
    web = TestClient(app)
    assert web.get("/camera").json() == {"adjusting": True, "detecting": True, "zoom": 1.0, "min_zoom": 1.0, "max_zoom": 5.0}
    assert web.post("/camera", json={"zoom": 1.5}).json()["zoom"] == 1.5
    assert web.post("/camera", json={"zoom": 99}).json()["zoom"] == 5.0
    assert web.post("/camera", json={"adjusting": False}).json()["adjusting"] is False
    assert web.post("/camera", json={"zoom": "wide"}).status_code == 422 and camera.zoom == 5.0


def test_close_up_needs_three_equal_readings_and_forgets():
    reader = CloseUpReader(None)
    two, other = ParsedCapacitor(rating="2.00", voltage="440 VAC"), ParsedCapacitor(rating="2.50")
    for read in (two, two):
        reader.add(read, "picture")
    assert reader.result == (None, "picture")
    reader.add(ParsedCapacitor(rating="2.00"), "picture")
    assert reader.result[0].rating == "2.00" and reader.result[0].voltage == "440 VAC"
    reader.add(other, "picture")
    assert reader.result == (None, "picture")
    reader.add(None, None)
    reader.add(None, None)
    assert reader.result == (None, None)


class Close:
    def show(self, image):
        read = ParsedCapacitor(rating="2.00", unit="MFD", voltage="440 VAC", confidence=.97)
        return read, np.zeros((960, 960, 3), np.uint8)

    def reset(self):
        pass


def test_test_reading_is_shown_and_is_never_green():
    line = Line()
    line.pipe._close_up = Close()
    line.pipe.preview(Frame(box(BROWN), 0, 0.0))
    state = line.state.snapshot()
    assert state["last_capacitor"]["rating"] == "2.00" and "2.00 MFD, 440 VAC" in state["message"]
    assert (state["status"], state["last_capacitor"]["status"], line.pipe.session.capacitors_read) == ("NONE", "NONE", 0)
    line.pipe.adjusted()
    assert line.state.snapshot()["last_capacitor"] is None


def test_loose_counter_is_steady():
    tops = [(100, 100, 40), (300, 100, 40)]
    lying = [(200, 300, 160, 80, 0)]
    counter = LooseCounter(lambda image: tops, lambda image, tops: lying)
    assert [counter.update(None) for _ in range(7)] == [None] * 6 + [(2, 1)]
    assert [o.kind for o in counter.overlays()] == ["circle", "circle", "polygon"]
    assert set(counter.overlays()[2].points) == {(120, 260), (280, 260), (120, 340), (280, 340)}
    lying.append((500, 300, 160, 80, 0))
    assert [counter.update(None) for _ in range(3)] == [(2, 1)] * 3  # a short mistake is not shown
    assert len(counter.overlays()) == 3
    assert [counter.update(None) for _ in range(6)][-1] == (2, 2)  # a real change is


class Loose:
    def update(self, image):
        return 4, 1

    def overlays(self):
        return []


def test_few_capacitors_are_counted_and_are_never_a_good_result():
    line = Line()
    line.pipe._loose = Loose()
    line.pipe.preview(Frame(box(BROWN), 0, 0.0))
    state = line.state.snapshot()
    assert "in view: 5 (4 standing, 1 lying)" in state["message"]
    assert state["status"] == "NONE" and state["count"] is None
    line.pipe.stopped(Frame(box(BROWN), 0, 0.0))
    assert "Detection is off" in line.state.snapshot()["message"]


def test_few_capacitors_in_the_real_check():
    line = Line()
    line.pipe._loose = Loose()
    line.lids.queue = [count(3, Status.AMBER, "Too few points")] * 9
    line.show(box(BROWN), 9)
    state = line.state.snapshot()
    assert "in the box: 5 (4 standing, 1 lying)" in state["message"] and state["count"]["count"] == 5
    assert state["status"] in ("AMBER", "RED") and line.pipe.session.count.count == 3


def test_label_is_shown_in_the_real_check_and_is_not_counted_as_read():
    line = Line()
    line.pipe._loose, line.pipe._close_up = Loose(), Close()
    line.lids.queue = [count(3, Status.AMBER, "Too few points")] * 9
    line.show(box(BROWN), 9)
    state = line.state.snapshot()
    assert "Label: 2.00 MFD, 440 VAC" in state["message"] and state["last_capacitor"]["rating"] == "2.00"
    assert state["status"] != "GREEN" and state["last_capacitor"]["status"] == "NONE"
    assert line.pipe.session.capacitors_read == 0


@pytest.mark.parametrize("texts,volts", [
    (["AMCAP 2.00 MFD 440", "VAC"], "440 VAC"), (["2.00 MFD", "440", "VAC"], "440 VAC"),
    (["2.00 MFD 440"], None), (["2.00 MFD", "VAC", "IS 2993"], None),
])
def test_volts(texts, volts):
    assert _volts([TextLine(text, 1.0, np.zeros((4, 2))) for text in texts]) == volts


@pytest.fixture(scope="module")
def close_up():
    cfg = load_config()
    reader = PrimaryReader(cfg["capacitor"]["reader"])
    return CloseUp(cfg, reader, reader)


@pytest.mark.parametrize("name,rating", [
    ("cap_2.00_a", "2.00"), ("cap_2.50_a", "2.50"), ("cap_3.15_a", "3.15"), ("cap_4.00_a", "4.00"),
    ("cap_blank_side", None), ("cap_base", None), ("cap_wire_end", None),
])
@pytest.mark.parametrize("turn", [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180])
def test_print_is_found_and_read_in_any_direction(close_up, name, rating, turn):
    """The hand photo, put at the side of a big brown picture."""
    photo = cv2.imread(str(SAMPLES / f"{name}.jpg"))
    photo = cv2.resize(photo, None, fx=1900 / max(photo.shape), fy=1900 / max(photo.shape), interpolation=cv2.INTER_AREA)
    photo = photo if turn is None else cv2.rotate(photo, turn)
    image = np.full((2160, 3840, 3), (75, 110, 145), np.uint8)
    image[200:200 + photo.shape[0], 1900:1900 + photo.shape[1]] = photo
    close_up._last = None
    read = close_up.look(image)[0] or close_up.look(image)[0]  # the second look searches with the other step
    assert (read.rating if read else None) in (rating, None)  # never a wrong rating
    assert (read.voltage if read else None) in ("440 VAC", None)
    if turn is None and name in ("cap_3.15_a", "cap_4.00_a"):
        assert read and read.voltage == "440 VAC"


@pytest.mark.parametrize("name,tops", [
    ("box_1_lying_blank", [(99, 58), (65, 332), (65, 387), (58, 444)]),
    ("box_1_lying_print", [(69, 69), (60, 361), (60, 413), (64, 464)]),
])
def test_lying_capacitor_is_found_with_either_side_up(name, tops):
    """Cut from the live phone view: four standing, one lying."""
    image, tops = cv2.imread(str(SAMPLES / f"{name}.jpg")), [(x, y, 27) for x, y in tops]
    (x, y, length, width, _), = find_lying(image, tops)
    assert 1.6 < length / width < 2.4 and 0 < x < image.shape[1] and 90 < y < 250
    assert find_lying(image, []) == []


def test_evidence_of_many_pictures():
    """Every picture is only 40% sure of the last digit. Together they are sure, and one bad picture does not matter."""
    digits = np.full((3, 11), 0.02)
    digits[0, 2] = digits[1, 5] = 0.8
    digits[2, 0], digits[2, 8] = 0.4, 0.25
    evidence = Evidence()
    assert evidence.answer() == (None, 0.0)
    evidence.add(digits)
    assert evidence.answer()[0] == "2.50" and evidence.answer()[1] < 0.7
    for _ in range(49):
        evidence.add(digits)
    assert evidence.answer()[0] == "2.50" and evidence.answer()[1] > 0.995 and evidence.pictures == 50
    covered = digits.copy()
    covered[1] = 0.01
    covered[1, 10] = 0.9
    for _ in range(100):
        evidence.add(covered)
    assert evidence.answer()[0] is None  # a digit that cannot be read


def test_evidence_needs_pictures_that_show_the_whole_rating():
    """A 2.50 seen one digit too far to the side: "?25" in nearly every picture must not become 2.25."""
    digits = np.full((3, 11), 0.01)
    digits[0, 10], digits[0, 2], digits[1, 2], digits[2, 5] = 0.5, 0.4, 0.9, 0.9
    evidence = Evidence()
    for _ in range(60):
        evidence.add(digits)
    assert evidence.answer()[0] is None
    assert evidence.answer(confirmed=True)[0] == "2.25"  # only if the text reader has read it too


def test_body_is_not_stretched_for_the_network():
    page, above, height = _page(np.full((454, 960, 3), 200, np.uint8))
    assert page.shape == (512, 960) and above == 29 / 512 and height == 454 / 512
    assert _page(np.zeros((521, 960), np.uint8))[0].shape == (512, 960)
