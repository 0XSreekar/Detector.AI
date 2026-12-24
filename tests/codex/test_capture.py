"""Phone tests use stand-ins for adb and scrcpy, with real sockets and a real ffmpeg. No phone is involved."""
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from capqc import capture
from capqc.config import load_config
from capqc.contracts import SourceError, VideoSource

SAMPLES = Path(__file__).resolve().parents[2] / "samples"

FAKE_ADB = """#!{python}
import os, socket, sys, time
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(" ".join(args) + "\\n")
if args == ["devices"]:
    print("List of devices attached\\n" + os.environ["FAKE_DEVICES"])
elif "shell" in args:
    if not os.environ.get("FAKE_VIDEO"):
        sys.exit("[server] ERROR: camera failed")
    time.sleep(0.3)
    listener = socket.create_server(("127.0.0.1", int(os.environ["FAKE_PORT"])))
    stream = listener.accept()[0]
    stream.sendall(open(os.environ["FAKE_VIDEO"], "rb").read())
    time.sleep(float(os.environ.get("FAKE_HOLD", "0")))
"""
FAKE_SCRCPY = """#!{python}
import sys
print("scrcpy 9.8.7 <https://github.com/Genymobile/scrcpy>" if "--version" in sys.argv else "    - 320x240\\n    - 640x480")
"""


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def phone(cfg, tmp_path, monkeypatch):
    """A Mac with stand-ins for adb and scrcpy, one phone connected."""
    (tmp_path / "bin").mkdir()
    for name, code in (("adb", FAKE_ADB), ("scrcpy", FAKE_SCRCPY)):
        tool = tmp_path / "bin" / name
        tool.write_text(code.format(python=sys.executable))
        tool.chmod(0o755)
    server = tmp_path / "share" / "scrcpy" / "scrcpy-server"
    server.parent.mkdir(parents=True)
    server.touch()
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    cfg["capture"].update(width=320, height=240, port=port)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "adb.log"))
    monkeypatch.setenv("FAKE_PORT", str(port))
    monkeypatch.setenv("FAKE_DEVICES", "SERIAL1\tdevice")
    return tmp_path


def make_video(path, frames=30, size="320x240", *options):
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30", "-frames:v", str(frames), *options, str(path)],
        check=True,
    )  # fmt: skip
    return path


# Files


def test_image_is_repeated_until_closed(cfg):
    source = capture.open_source(SAMPLES / "belt_2.50.jpg", cfg)
    assert isinstance(source, VideoSource)
    frames = source.frames()
    first, second = next(frames), next(frames)
    assert first.image.shape == (2576, 1190, 3) and first.image.dtype == np.uint8
    assert second.index > first.index and second.timestamp > first.timestamp
    first.image[:] = 0
    assert next(frames).image.any()  # drawing on one frame does not change the next
    source.close()
    assert list(frames) == []


def test_video_plays_at_real_speed_and_ends(cfg, tmp_path):
    video = make_video(tmp_path / "with space.mp4")
    start = time.monotonic()
    frames = list(capture.open_source(str(video), cfg).frames())
    assert 0.9 < time.monotonic() - start < 2.0
    assert frames[-1].index == 29


def test_slow_reader_gets_the_newest_frame_only(cfg, tmp_path):
    seen = []
    for frame in capture.open_source(make_video(tmp_path / "v.mp4"), cfg).frames():
        seen.append(frame.index)
        time.sleep(0.2)
    assert len(seen) <= 7
    assert seen[-1] == 29


def test_missing_or_unreadable_file(cfg, tmp_path):
    with pytest.raises(SourceError, match="not found"):
        capture.open_source(tmp_path / "no.mp4", cfg)
    for name in ("broken.mp4", "broken.jpg"):
        (tmp_path / name).write_bytes(b"not a video")
        with pytest.raises(SourceError, match="Cannot read"):
            capture.open_source(tmp_path / name, cfg)


# Phone errors


@pytest.mark.parametrize("missing", ["adb", "scrcpy", "ffmpeg"])
def test_missing_tool(cfg, monkeypatch, missing):
    monkeypatch.setattr(capture.shutil, "which", lambda name: None if name == missing else f"/x/{name}")
    with pytest.raises(SourceError, match=f"{missing} is not installed"):
        capture.open_source("phone", cfg)


@pytest.mark.parametrize(
    "devices, message",
    [
        ("", "No phone found"),
        ("SERIAL1\tunauthorized", "tap Allow"),
        ("SERIAL1\toffline", "not ready"),
        ("SERIAL1\tdevice\nSERIAL2\tdevice", "2 phones"),
    ],
)
def test_phone_not_ready(cfg, phone, monkeypatch, devices, message):
    monkeypatch.setenv("FAKE_DEVICES", devices)
    with pytest.raises(SourceError, match=message):
        capture.open_source("phone", cfg)


def test_size_not_supported(cfg, phone):
    cfg["capture"].update(width=3840, height=2160)
    with pytest.raises(SourceError, match="does not support 3840x2160.*320x240, 640x480"):
        capture.open_source("phone", cfg)


def test_camera_failure_shows_the_message_of_the_phone(cfg, phone):
    with pytest.raises(SourceError, match="camera failed"):
        capture.open_source("phone", cfg)
    assert "forward --remove" in (phone / "adb.log").read_text()


# Phone video through real sockets and ffmpeg


def test_stand_in_phone_video(cfg, phone, monkeypatch):
    video = make_video(phone / "cam.hevc", 30, "320x240", "-c:v", "libx265", "-x265-params", "log-level=none")
    monkeypatch.setenv("FAKE_VIDEO", str(video))
    source = capture.open_source("phone", cfg, zoom=1.0)
    frames = source.frames()
    first = next(frames)
    assert first.image.shape == (240, 320, 3)
    with pytest.raises(SourceError, match="has stopped"):  # a camera that ends is an error, not a normal end
        for frame in frames:
            last = frame
    source.close()
    assert last.index == 29
    expected = cv2.VideoCapture(str(video))
    for _ in range(30):
        picture = expected.read()[1]
    assert np.abs(last.image.astype(int) - picture).mean() < 3
    log = (phone / "adb.log").read_text()
    assert "com.genymobile.scrcpy.Server 9.8.7 " in log
    for option in ("raw_stream=true", "video_source=camera", "camera_size=320x240", "camera_zoom=1.0", "video_codec=h265"):
        assert option in log


def test_close_stops_the_thread_and_the_processes(cfg, phone, monkeypatch):
    video = make_video(phone / "cam.hevc", 30, "320x240", "-c:v", "libx265", "-x265-params", "log-level=none")
    monkeypatch.setenv("FAKE_VIDEO", str(video))
    monkeypatch.setenv("FAKE_HOLD", "60")
    processes = []
    real = subprocess.Popen
    monkeypatch.setattr(capture.subprocess, "Popen", lambda *a, **k: processes.append(real(*a, **k)) or processes[-1])
    source = capture.open_source("phone", cfg)
    next(source.frames())
    start = time.monotonic()
    source.close()
    assert time.monotonic() - start < 3
    assert not source._thread.is_alive()
    assert all(process.poll() is not None for process in processes)


def test_turned_picture_is_an_error(cfg, phone, monkeypatch):
    video = make_video(phone / "cam.hevc", 30, "240x320", "-c:v", "libx265", "-x265-params", "log-level=none")
    monkeypatch.setenv("FAKE_VIDEO", str(video))
    source = capture.open_source("phone", cfg)
    with pytest.raises(SourceError, match="has stopped"):
        list(source.frames())
    source.close()


@pytest.mark.phone
def test_real_phone(cfg):
    if shutil.which("adb") is None:
        pytest.fail("adb is not installed")
    source = capture.open_source("phone", cfg)
    try:
        frames = source.frames()
        first = next(frames)
        assert first.image.shape == (cfg["capture"]["height"], cfg["capture"]["width"], 3)
        assert first.image.std() > 1  # not a plain black picture
        while (last := next(frames)).timestamp - first.timestamp < 10:
            pass
        rate = last.index / (last.timestamp - first.timestamp)
        print(f"{rate:.1f} pictures per second")
        assert rate > 15
    finally:
        source.close()
