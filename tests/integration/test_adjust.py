"""Adjusting the camera: the picture only, then a clean start."""
import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient
from helpers import cap, count, label
from test_pipeline import Line
from test_scene import BROWN, WHITE, belt, box

from capqc import capture, main
from capqc.config import load_config
from capqc.contracts import AppState, Frame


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
    assert seen == ["preview"] * 4 + ["adjusted"] + ["step"] * 3


def test_camera_page_calls():
    app, camera = FastAPI(), main.Camera(1.0)
    main.add_camera_routes(app, camera)
    web = TestClient(app)
    assert web.get("/camera").json() == {"adjusting": True, "zoom": 1.0, "min_zoom": 1.0, "max_zoom": 5.0}
    assert web.post("/camera", json={"zoom": 1.5}).json()["zoom"] == 1.5
    assert web.post("/camera", json={"zoom": 99}).json()["zoom"] == 5.0
    assert web.post("/camera", json={"adjusting": False}).json()["adjusting"] is False
    assert web.post("/camera", json={"zoom": "wide"}).status_code == 422 and camera.zoom == 5.0
