import sys
import threading
import types

import pytest

from capqc import main
from capqc.config import load_config
from capqc.contracts import AppState, SourceError


@pytest.mark.parametrize("source,live", [("phone", True), ("webcam", True), ("webcam:1", True),
                                         ("webcam.mp4", False), (r"C:\videos\box.mp4", False)])
def test_a_camera_is_waited_for_and_a_file_is_not(source, live):
    assert main._live(source) is live


def test_a_missing_webcam_is_shown_and_tried_again(monkeypatch):
    stop, state, tries = threading.Event(), AppState(), []

    def missing(source, cfg):
        tries.append(source)
        if len(tries) == 2:
            stop.set()
        raise SourceError("No webcam found.")
    monkeypatch.setattr("capqc.capture.open_source", missing)
    monkeypatch.setattr(main, "build", lambda cfg, state: None)
    monkeypatch.setattr(main, "_RETRY_SECONDS", 0)
    main.run(load_config(), state, "webcam:1", stop, main.Camera(1.0))
    seen = state.snapshot()
    assert tries == ["webcam:1"] * 2 and seen["message"] == "Waiting for the webcam" and "webcam" in seen["error"]


def test_the_alarm_sounds_three_times_on_windows(monkeypatch):
    played, done = [], threading.Event()

    def play(name, flags):
        played.append(name)
        if len(played) == 3:
            done.set()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winsound", types.SimpleNamespace(PlaySound=play, SND_ALIAS=1))
    main.sound_alarm()
    assert done.wait(2) and played == ["SystemHand"] * 3
