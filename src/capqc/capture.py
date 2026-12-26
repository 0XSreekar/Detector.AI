"""Live video from a phone, webcam, video file or image. Always the newest frame, never a backlog."""
from __future__ import annotations

import logging
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Union

import cv2
import numpy as np

from capqc.contracts import Frame, SourceError, VideoSource

IMAGE_FPS = 30.0
START_SECONDS = 15.0  # the phone needs a moment to start the server and the camera
STALL_SECONDS = 10.0  # no new frame for this long means the source has stopped
SERVER_ON_PHONE = "/data/local/tmp/capqc-scrcpy-server.jar"
FFMPEG_FORMAT = {"h265": "hevc", "h264": "h264"}
_CAMERA_KEYS = ("fps", "high_speed", "torch")
_fallbacks: dict[tuple, str] = {}
_log = logging.getLogger(__name__)


class _NewestFrame:
    """Runs `read` in a thread and hands out only its newest picture. `read` returns None at the end."""

    def __init__(
        self, read: Callable[[], Optional[np.ndarray]], stop: Callable[[], None] = lambda: None,
        *, finish: Callable[[], None] = lambda: None,
    ) -> None:
        self._read = read
        self._stop = stop
        self._finish = finish
        self._changed = threading.Condition()
        self._frame: Optional[Frame] = None
        self._error: Optional[Exception] = None
        self._ended = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self) -> "_NewestFrame":
        if not self._thread.ident:
            self._thread.start()
        return self

    def _run(self) -> None:
        index = 0
        try:
            while not self._closed:
                image = self._read()
                if image is None:
                    break
                with self._changed:
                    self._frame = Frame(image, index, time.monotonic())
                    self._changed.notify_all()
                index += 1
        except Exception as error:  # handed to the caller of frames(), never lost in the thread
            self._error = error
        finally:
            self._finish()  # Only the reader can safely release a webcam, even if close() times out.
        with self._changed:
            self._ended = True
            self._changed.notify_all()

    def frames(self) -> Iterator[Frame]:
        self.start()
        last = -1
        while True:
            with self._changed:
                fresh = self._changed.wait_for(
                    lambda: self._ended or self._closed or (self._frame is not None and self._frame.index > last),
                    STALL_SECONDS,
                )
                frame, ended, error = self._frame, self._ended, self._error
            if self._closed:
                return
            if not fresh:
                raise SourceError(f"No new picture for {STALL_SECONDS:.0f} seconds. The video has stopped.")
            if frame is not None and frame.index > last:
                last = frame.index
                yield frame
            elif ended:
                if error is not None:
                    raise error if isinstance(error, SourceError) else SourceError(str(error)) from error
                return

    def close(self) -> None:
        self._closed = True
        with self._changed:
            self._changed.notify_all()
        self._stop()
        if self._thread.ident:
            self._thread.join(timeout=5)


def open_source(spec: Union[str, Path], cfg: dict, zoom: Optional[float] = None) -> VideoSource:
    """Open phone, webcam[:index], or a video or image file. Zoom applies to cameras only."""
    if str(spec) == "phone":
        return _open_phone(cfg["capture"], zoom)
    webcam = re.fullmatch(r"webcam(?::([0-9]+))?", str(spec))
    if webcam:
        return _open_webcam(int(webcam[1] or 0), cfg["capture"]["zoom"] if zoom is None else zoom)
    path = Path(spec).expanduser()
    if not path.is_file():
        raise SourceError(f"File not found: {path}")
    return _open_image(path) if cv2.haveImageReader(str(path)) else _open_video(path)


def _open_webcam(index: int, zoom: float) -> _NewestFrame:
    missing = ("No webcam found. Connect it, close other programs that use it, "
               "and allow camera access in the Windows settings.")
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    try:
        camera = cv2.VideoCapture(index, backend)
    except cv2.error as error:
        raise SourceError(missing) from error

    def picture() -> Optional[np.ndarray]:
        try:
            ok, image = camera.read()
        except cv2.error:
            return None
        return image if ok else None

    def try_size(width: int, height: int) -> Optional[np.ndarray]:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return picture()

    try:
        if not camera.isOpened():
            raise SourceError(missing)
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        best = None
        for width, height in ((3840, 2160), (1920, 1080), (1280, 720)):
            first = try_size(width, height)
            if first is None:
                continue
            h, w = first.shape[:2]
            if w >= 0.9 * width:
                break
            if best is None or w > best[0]:
                best = (w, h)
        else:
            first = try_size(*best) if best else None
            if first is None:
                raise SourceError(missing)
    except BaseException:
        camera.release()
        raise

    h, w = first.shape[:2]
    if w < 1920:
        _log.warning("The webcam gives only %dx%d. Small print needs 1920x1080.", w, h)
    else:
        _log.info("Webcam %d at %dx%d", index, w, h)
    waiting = [first]

    def read() -> np.ndarray:
        image = waiting.pop() if waiting else picture()
        if image is None:
            raise SourceError("The webcam has stopped.")
        if zoom > 1:
            h, w = image.shape[:2]
            cw, ch = max(1, round(w / zoom)), max(1, round(h / zoom))
            x, y = (w - cw) // 2, (h - ch) // 2
            return image[y:y + ch, x:x + cw]
        return image

    return _NewestFrame(read, finish=camera.release).start()


def _pacer(fps: float) -> Callable[[], None]:
    """Each call waits until the next frame is due, so a file plays at its real speed."""
    start: Optional[float] = None
    count = 0

    def wait() -> None:
        nonlocal start, count
        start = time.monotonic() if start is None else start
        time.sleep(max(0.0, start + count / fps - time.monotonic()))
        count += 1

    return wait


def _open_image(path: Path) -> _NewestFrame:
    image = cv2.imread(str(path))
    if image is None:
        raise SourceError(f"Cannot read this image: {path}")
    wait = _pacer(IMAGE_FPS)

    def read() -> np.ndarray:
        wait()
        return image.copy()  # the caller may draw on it

    return _NewestFrame(read)


def _open_video(path: Path) -> _NewestFrame:
    video = cv2.VideoCapture(str(path))
    ok, first = video.read()
    if not ok:
        raise SourceError(f"Cannot read this video: {path}")
    fps = video.get(cv2.CAP_PROP_FPS)
    wait = _pacer(fps if 1 <= fps <= 240 else IMAGE_FPS)
    waiting = [first]

    def read() -> Optional[np.ndarray]:
        image = waiting.pop() if waiting else video.read()[1]
        if image is not None:
            wait()
        return image

    return _NewestFrame(read)


# Phone: scrcpy's standalone server, see "Standalone server" in scrcpy's doc/develop.md


def _tool(name: str, install: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SourceError(f"{name} is not installed. Run: {install}")
    return path


def _run(*args: str) -> str:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=START_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SourceError(f"Command failed: {' '.join(args)}: {error}") from error
    if done.returncode != 0:
        raise SourceError(f"Command failed: {' '.join(args)}: {(done.stderr or done.stdout).strip()}")
    return done.stdout


def _find_phone(adb: str) -> str:
    """Serial number of the one phone that is ready."""
    rows = [line.split() for line in _run(adb, "devices").splitlines()[1:]]
    states = {row[0]: row[1] for row in rows if len(row) >= 2}
    ready = [serial for serial, state in states.items() if state == "device"]
    if len(ready) == 1:
        return ready[0]
    if ready:
        raise SourceError(f"{len(ready)} phones are connected. Leave only the camera phone connected.")
    if "unauthorized" in states.values():
        raise SourceError("The phone has not allowed this Mac. Unlock the phone and tap Allow.")
    if states:
        raise SourceError(f"The phone is not ready ({', '.join(states.values())}). Unplug the cable and connect it again.")
    raise SourceError("No phone found. Connect the cable and turn on USB debugging.")


def _server_file(scrcpy: str) -> tuple[Path, str]:
    """The server that came with the installed scrcpy, and its exact version. The two must match."""
    found = re.search(r"^scrcpy v?(\d\S*)", _run(scrcpy, "--version"), re.MULTILINE)
    if not found:
        raise SourceError("Cannot read the version from: scrcpy --version")
    server = Path(scrcpy).resolve().parents[1] / "share" / "scrcpy" / "scrcpy-server"
    if not server.is_file():
        raise SourceError(f"scrcpy server file not found: {server}")
    return server, found.group(1)


def _check_camera_settings(capture: dict) -> None:
    if "fps" in capture:
        fps = capture["fps"]
        # The server parses camera_fps with Integer.parseInt.
        if type(fps) not in (int, float) or not 0 < fps <= 2147483647 or fps != int(fps):
            raise SourceError(f"capture.fps must be a positive whole number up to 2147483647, found {fps!r}")
    for key in ("high_speed", "torch"):
        if key in capture and not isinstance(capture[key], bool):
            raise SourceError(f"capture.{key} must be true or false, found {capture[key]!r}")


def _server_command(adb: str, serial: str, version: str, capture: dict, zoom: float) -> List[str]:
    command = [
        adb, "-s", serial, "shell", f"CLASSPATH={SERVER_ON_PHONE}",
        "app_process", "/", "com.genymobile.scrcpy.Server", version,
        "tunnel_forward=true", "audio=false", "control=false", "cleanup=false", "raw_stream=true",
        "video_source=camera", "camera_facing=back",
        f"camera_size={capture['width']}x{capture['height']}", f"camera_zoom={zoom}",
        f"video_codec={capture['codec']}", f"video_bit_rate={capture['bit_rate']}",
    ]  # fmt: skip
    if "fps" in capture:
        command.append(f"camera_fps={int(capture['fps'])}")
    for key in ("high_speed", "torch"):
        if key in capture:
            command.append(f"camera_{key}={str(capture[key]).lower()}")
    return command


def _decoder_command(ffmpeg: str, capture: dict, hardware: bool = True) -> List[str]:
    fps = int(capture.get("fps", 0))
    # Keep crop's size check, and discard frames before conversion to BGR.
    filters = f"crop={capture['width']}:{capture['height']}"
    if fps > 30:
        filters = f"framestep={(fps + 29) // 30},{filters}"
    return [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-flags", "low_delay", "-probesize", "32",
        *(["-hwaccel", "videotoolbox"] if hardware and fps > 30 else []),
        "-f", FFMPEG_FORMAT[capture["codec"]], "-i", "pipe:0",
        "-vf", filters,
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]  # fmt: skip


def _connect(port: int, server: subprocess.Popen) -> Optional[socket.socket]:
    """adb accepts the connection before the server listens, so only the first byte proves that video arrives."""
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline and server.poll() is None:
        try:
            stream = socket.create_connection(("127.0.0.1", port), timeout=START_SECONDS)
        except OSError:
            time.sleep(0.1)
            continue
        try:
            if stream.recv(1, socket.MSG_PEEK):
                stream.settimeout(None)
                return stream
        except OSError:
            pass
        stream.close()
        time.sleep(0.1)
    return None


class _NoPicture(SourceError):
    """Camera startup failed, possibly because of the requested mode."""


class _HardwareUnavailable(SourceError):
    """FFmpeg could not start VideoToolbox."""


def _why_no_video(scrcpy: str, serial: str, size: str, log: str) -> SourceError:
    try:
        listed = re.findall(r"\b\d{3,5}x\d{3,5}\b", _run(scrcpy, "-s", serial, "--list-camera-sizes"))
    except SourceError:
        listed = []
    if listed and size not in listed:
        return SourceError(f"The phone camera does not support {size}. It supports: {', '.join(dict.fromkeys(listed))}")
    return _NoPicture(f"The phone did not start its camera at {size}. Message from the phone: {log or 'none'}")


def _open_phone(capture: dict, zoom: Optional[float]) -> _NewestFrame:
    if capture["codec"] not in FFMPEG_FORMAT:
        raise SourceError(f"capture.codec must be one of {', '.join(FFMPEG_FORMAT)}, found {capture['codec']!r}")
    _check_camera_settings(capture)
    adb = _tool("adb", "brew install --cask android-platform-tools")
    scrcpy = _tool("scrcpy", "brew install scrcpy")
    ffmpeg = _tool("ffmpeg", "brew install ffmpeg")
    serial = _find_phone(adb)
    server_file, version = _server_file(scrcpy)
    _run(adb, "-s", serial, "push", str(server_file), SERVER_ON_PHONE)

    # Zoom changes and reconnects reopen the same mode, possibly with a fresh config.
    mode = (serial, capture["width"], capture["height"], capture["codec"], *(capture.get(k) for k in _CAMERA_KEYS))
    while True:
        fallback = _fallbacks.get(mode)
        if fallback == "defaults":
            capture = {k: v for k, v in capture.items() if k not in _CAMERA_KEYS}
        hardware = fallback is None and capture.get("fps", 0) > 30
        try:
            return _start_phone(adb, serial, scrcpy, version, ffmpeg, capture, zoom, hardware)
        except _HardwareUnavailable:
            _log.warning("VideoToolbox unavailable. Retrying with software decoding.")
            _fallbacks[mode] = "software"
        except _NoPicture as error:
            if not any(key in capture for key in _CAMERA_KEYS):
                raise
            _log.warning("No first picture. Retrying without fps, high_speed and torch for this session. %s", error)
            _fallbacks[mode] = "defaults"


def _start_phone(
    adb: str, serial: str, scrcpy: str, version: str, ffmpeg: str, capture: dict, zoom: Optional[float], hardware: bool
) -> _NewestFrame:
    width, height, port = capture["width"], capture["height"], capture["port"]

    log = tempfile.TemporaryFile()
    processes: List[subprocess.Popen] = []
    stream: Optional[socket.socket] = None

    def log_text() -> str:
        log.seek(0)
        return " | ".join(log.read().decode(errors="replace").split("\n")[-6:]).strip(" |")

    def stop() -> None:
        if stream is not None:
            stream.close()
        for process in processes:
            process.kill()
            process.wait()
        # The server on the phone ends by itself when its connection closes.
        subprocess.run([adb, "-s", serial, "forward", "--remove", f"tcp:{port}"], capture_output=True)

    _run(adb, "-s", serial, "forward", f"tcp:{port}", "localabstract:scrcpy")
    try:
        command = _server_command(adb, serial, version, capture, capture["zoom"] if zoom is None else zoom)
        processes.append(subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log))
        stream = _connect(port, processes[0])
        if stream is None:
            raise _why_no_video(scrcpy, serial, f"{width}x{height}", log_text())
        decoder = subprocess.Popen(
            _decoder_command(ffmpeg, capture, hardware), stdin=stream, stdout=subprocess.PIPE, stderr=log, bufsize=0
        )
        processes.append(decoder)
    except BaseException:
        stop()
        raise

    def read() -> np.ndarray:
        image = np.empty((height, width, 3), np.uint8)
        left = memoryview(image).cast("B")
        while left:
            got = decoder.stdout.readinto(left)
            if not got:
                raise SourceError(f"The phone video has stopped. {log_text()}".strip())
            left = left[got:]
        return image

    source = _NewestFrame(read, stop).start()  # start now, so no backlog builds up in the pipes
    if any(key in capture for key in _CAMERA_KEYS):
        try:
            # Each iterator starts at the newest frame, so the caller can still see this picture.
            next(source.frames())
        except SourceError as error:
            source.close()
            # The decisive FFmpeg error can precede the last six lines shown to the operator.
            log.seek(0)
            diagnostic = log.read().decode(errors="replace")
            if "Parsed_crop" in diagnostic:
                raise  # a turned or too-small image is a size error
            if hardware and re.search(
                r"videotoolbox|hwaccel|hardware (accel|decod)|device (setup|creation) failed|no device available",
                diagnostic, re.I,
            ):
                raise _HardwareUnavailable(str(error)) from error
            raise _NoPicture(str(error)) from error
    return source
