"""Webcam capture with a fake VideoCapture only."""
import logging
import threading
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

from capqc import capture
from capqc.contracts import SourceError


@pytest.fixture
def webcam(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    camera = factory.return_value
    camera.isOpened.return_value = True
    camera.set.return_value = False  # Backends can ignore requested properties.
    return camera


@pytest.mark.parametrize("spec,index,platform,backend,failures,zoom,cut", [
    ("webcam", 0, "darwin", cv2.CAP_ANY, 0, None, np.s_[3:9, 960:2880]),
    ("webcam:1", 1, "win32", cv2.CAP_DSHOW, 1, 1, np.s_[:, :]),
    ("webcam:2", 2, "win32", cv2.CAP_DSHOW, 2, 1.5, np.s_[2:10, 213:1066]),
])
def test_webcam_modes_and_crop(webcam, cfg, monkeypatch, caplog, spec, index, platform, backend, failures, zoom, cut):
    monkeypatch.setattr(capture.sys, "platform", platform)
    cfg["capture"]["zoom"] = 2
    width = (3840, 1920, 1280)[failures]
    image = np.arange(12 * width * 3, dtype=np.uint8).reshape(12, width, 3)
    webcam.read.side_effect = [(False, None)] * failures + [(True, image), (False, None)]
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        source = capture.open_source(spec, cfg, zoom)
    try:
        frames = source.frames()
        np.testing.assert_array_equal(next(frames).image, image[cut])
        with pytest.raises(SourceError, match="webcam has stopped"):
            next(frames)
    finally:
        source.close()
    cv2.VideoCapture.assert_called_once_with(index, backend)
    assert len(caplog.messages) == 1 and f"{width}x12" in caplog.messages[0]
    settings = webcam.set.call_args_list
    assert settings[:4] == [
        call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
        call(cv2.CAP_PROP_FRAME_WIDTH, 3840),
        call(cv2.CAP_PROP_FRAME_HEIGHT, 2160),
        call(cv2.CAP_PROP_FPS, 30),
    ]
    assert call(cv2.CAP_PROP_AUTOFOCUS, 1) in settings
    assert call(cv2.CAP_PROP_BUFFERSIZE, 1) in settings
    sizes = [value for (prop, value), _ in settings if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    assert sizes == [3840, 2160, 1920, 1080, 1280, 720][:2 * (failures + 1)]
    webcam.release.assert_called_once_with()


@pytest.mark.parametrize("width,height,attempts", [(1920, 1080, 2), (1280, 720, 3), (640, 480, 4)])
def test_webcam_silent_fallback(webcam, cfg, monkeypatch, caplog, width, height, attempts):
    monkeypatch.setattr(capture.sys, "platform", "win32")
    settings, requested = {}, []
    webcam.set.side_effect = settings.__setitem__

    def read():
        if cv2.CAP_PROP_FRAME_WIDTH not in settings:
            return False, None
        size = settings.pop(cv2.CAP_PROP_FRAME_WIDTH), settings.pop(cv2.CAP_PROP_FRAME_HEIGHT)
        requested.append(size)
        w, h = size if size == (width, height) else (640, 480)
        return True, np.full((h, w, 3), len(requested), np.uint8)

    webcam.read.side_effect = read
    source = capture.open_source("webcam", cfg, zoom=1)
    try:
        image = next(source.frames()).image
        assert image.shape == (height, width, 3) and image[0, 0, 0] == attempts
    finally:
        source.close()
    assert requested == [(3840, 2160), (1920, 1080), (1280, 720), (640, 480)][:attempts]
    warning = f"The webcam gives only {width}x{height}. Small print needs 1920x1080."
    assert caplog.messages == ([warning] if width < 1920 else [])


@pytest.mark.parametrize("opened", [False, True])
def test_no_webcam(webcam, cfg, opened):
    webcam.isOpened.return_value = opened
    webcam.read.return_value = False, None
    with pytest.raises(SourceError) as error:
        capture.open_source("webcam", cfg)
    assert str(error.value) == (
        "No webcam found. Connect it, close other programs that use it, "
        "and allow camera access in the Windows settings."
    )
    assert webcam.read.call_count == (3 if opened else 0)
    webcam.release.assert_called_once_with()


def test_newest_only_and_close_during_read(webcam, cfg, monkeypatch):
    reading, resume = threading.Event(), threading.Event()
    images = iter(np.full((4, 3840, 3), i, np.uint8) for i in range(5))

    def read():
        image = next(images, None)
        if image is None:
            reading.set()
            resume.wait(5)
        return image is not None, image

    webcam.read.side_effect = read
    source = capture.open_source("webcam", cfg, zoom=2)
    try:
        assert reading.wait(2)
        frame = next(source.frames())
        assert frame.index == 4 and frame.image.shape == (2, 1920, 3) and (frame.image == 4).all()
        with monkeypatch.context() as patch:
            patch.setattr(source._thread, "join", lambda timeout: None)  # Simulate a join timeout.
            source.close()
            webcam.release.assert_not_called()
    finally:
        resume.set()
        source.close()
    assert not source._thread.is_alive()
    webcam.release.assert_called_once_with()
