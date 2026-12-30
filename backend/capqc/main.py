"""Starts everything: python -m capqc.main --source phone"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
from pydantic import BaseModel, Field

from capqc.config import load_config
from capqc.contracts import AppState, CapacitorRead, Frame, ModelMissing, Overlay, Scene, SourceError, Status
from capqc import rating_net
from capqc.loose_count import LooseCounter, words
from capqc.scene import SceneDetector
from capqc.session import BoxSession

log = logging.getLogger("capqc")
_COLOURS = {  # BGR
    Status.GREEN: (80, 200, 60), Status.RED: (60, 60, 230),
    Status.AMBER: (0, 180, 255), Status.NONE: (220, 220, 220),
}
_BOXES = (Scene.OPEN_BOX, Scene.CLOSED_BOX)
_BELT = (Scene.EMPTY, Scene.CAPACITOR)
_WAITING = {
    Scene.CAPACITOR: "Reading the capacitor",
    Scene.OPEN_BOX: "Counting",
    Scene.CLOSED_BOX: "Reading the sticker",
}
_RETRY_SECONDS = 3.0
_TEST = "Test reading"
_ALARM = "for i in 1 2 3; do afplay /System/Library/Sounds/Sosumi.aiff; done"  # macOS


def sound_alarm() -> None:
    """Three warning sounds from this computer, without holding up the video."""
    if sys.platform == "win32":
        import winsound
        threading.Thread(target=lambda: [winsound.PlaySound("SystemHand", winsound.SND_ALIAS) for _ in range(3)],
                         daemon=True).start()
        return
    try:
        subprocess.Popen(["/bin/sh", "-c", _ALARM], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as error:
        log.error("The alarm sound could not be played: %s", error)


def draw(image: np.ndarray, overlays: Iterable[Overlay], width: int) -> np.ndarray:
    """A smaller copy of the frame with the overlays on it."""
    scale = min(1.0, width / image.shape[1])
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for item in overlays:
        colour = _COLOURS[item.status]
        points = [(round(x * scale), round(y * scale)) for x, y in item.points]
        if item.kind == "circle":
            cv2.circle(out, points[0], max(2, round(item.radius * scale)), colour, 2, cv2.LINE_AA)
        elif item.kind == "polygon":
            cv2.polylines(out, [np.array(points, np.int32)], True, colour, 2, cv2.LINE_AA)
        if item.text:
            cv2.putText(out, item.text, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, item.text, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
    return out


def add_inset(picture: np.ndarray, inset: np.ndarray, caption: str) -> None:
    """The zoomed print in the top right corner, with what was read under it."""
    side = min(picture.shape[:2]) // 2  # an upright picture is narrower than half its height
    left = picture.shape[1] - side
    picture[:side, left:] = cv2.resize(inset, (side, side), interpolation=cv2.INTER_AREA)
    bar = side // 6
    picture[side:side + bar, left:] = (30, 24, 20)
    cv2.rectangle(picture, (left, 0), (picture.shape[1] - 1, side + bar), (255, 255, 255), 2)
    cv2.putText(picture, caption, (left + 12, side + bar * 2 // 3), cv2.FONT_HERSHEY_SIMPLEX, side / 400,
                (255, 255, 255), 2, cv2.LINE_AA)


class Camera:
    """What the operator sets on the page. While adjusting, the picture is shown and nothing is checked."""

    MIN_ZOOM, MAX_ZOOM = 1.0, 5.0

    def __init__(self, zoom: float) -> None:
        self.adjusting, self.detecting, self.zoom = True, True, float(zoom)

    def set(self, adjusting: Optional[bool] = None, zoom: Optional[float] = None,
            detecting: Optional[bool] = None) -> dict:
        if zoom is not None:
            self.zoom = round(min(max(zoom, self.MIN_ZOOM), self.MAX_ZOOM), 1)
        if adjusting is not None:
            self.adjusting = adjusting
        if detecting is not None:
            self.detecting = detecting
        return self.snapshot()

    def snapshot(self) -> dict:
        return {"adjusting": self.adjusting, "detecting": self.detecting, "zoom": self.zoom,
                "min_zoom": self.MIN_ZOOM, "max_zoom": self.MAX_ZOOM}


class CameraChange(BaseModel):
    adjusting: Optional[bool] = None
    detecting: Optional[bool] = None
    zoom: Optional[float] = Field(default=None, allow_inf_nan=False)


def add_camera_routes(app, camera: Camera) -> None:
    @app.get("/camera")
    async def get_camera() -> dict:
        return camera.snapshot()

    @app.post("/camera")
    async def set_camera(change: CameraChange) -> dict:
        return camera.set(change.adjusting, change.zoom, change.detecting)


def _at_the_edge(overlays: list, image: np.ndarray) -> bool:
    """Text that touches the edge of the picture can miss a digit. Without marks nobody can tell."""
    size = np.array(image.shape[1::-1])
    points = np.array([p for mark in overlays for p in mark.points])
    return not len(points) or bool((points < .03 * size.max()).any() or (points > size - .03 * size.max()).any())


class Pipeline:
    """One frame in, the shared state updated. The readers are passed in, so tests can replace them."""

    def __init__(self, cfg: dict, state: AppState, capacitors, counter, stickers,
                 alarm=sound_alarm, close_up=None, loose=None) -> None:
        self._cfg, self._state = cfg, state
        self._capacitors, self._counter, self._stickers = capacitors, counter, stickers
        self._alarm, self._close_up, self._loose = alarm, close_up, loose
        self._marks, self._smooth = ([], None, ""), False
        self._loose_seen, self._loose_time, self._inset = None, 0.0, (None, "")
        self._scenes = SceneDetector(cfg, loose.find_tops if loose else None)
        self.session = BoxSession(cfg)
        self._scene = Scene.EMPTY
        self._belt_seen = True
        self._label_done = False
        self._fps = 0.0
        self._last_time: Optional[float] = None

    def step(self, frame: Frame) -> None:
        scene = self._scenes.update(frame.image)
        if scene is not self._scene:
            if scene in _BOXES and self._scene not in _BOXES:
                self._flush_capacitors(frame)
            self._enter(scene)
        overlays, self._inset = [], (None, "")
        # A frame is read only when it shows the settled scene itself. While a box arrives the scene
        # is still the old one, and a white box has the shape of a capacitor.
        seen = self._scenes.seen
        if seen in _BOXES and seen is scene:
            overlays = self._count_lids(frame) if scene is Scene.OPEN_BOX else self._read_sticker(frame)
        elif scene in _BELT and (seen in _BELT or seen is None):  # None: the belt moves on while a box comes in
            overlays = self._read_capacitors(frame)
        if seen is None:
            overlays = [*overlays, Overlay("text", ((40, 80),), Status.NONE, "Item is not fully in view")]
        self._publish(frame, overlays, *self._inset)

    def _flush_capacitors(self, frame: Frame) -> None:
        """A box is here: report a capacitor that left unread, so it cannot be forgotten."""
        nothing = dataclasses.replace(frame, image=np.zeros_like(frame.image))
        for _ in range(self._cfg["capacitor"]["lost_after_frames"] + 1):
            self._read_capacitors(nothing)

    def _enter(self, scene: Scene) -> None:
        if self._scene is Scene.CLOSED_BOX and not self._label_done:
            self._judge_label(self._stickers.finish())  # the box moved on while its sticker was still being read
        if scene in _BELT:
            self._belt_seen = True
            if self._scene in _BOXES:
                self._capacitors.reset()
        elif scene is Scene.OPEN_BOX:
            if self._counter:
                self._counter.reset()
            if self._belt_seen:  # a box that has just arrived, not the same one after a flicker
                self.session.clear_count()
                self._state.update(count=None)
                self._belt_seen = False
                if self.session.box_arrived():
                    self._alarm()
        else:
            self._stickers.reset()
            self._label_done = False
            # A side that is still coming in can belong to a new open box, so that box must count as new.
            self._belt_seen = self._belt_seen and self._scenes.cut_off
        self._scene = scene
        self._state.update(scene=scene)
        if scene is Scene.EMPTY:
            if self._state.snapshot()["message"].endswith(_WAITING[Scene.CLOSED_BOX]):
                self._state.update(status=Status.AMBER, message="The sticker was not read. Show the closed box again")
        else:  # the last result belongs to the last item, never to this one
            self._state.update(verdict=None, label=None)
            self._show_waiting(_WAITING[scene])

    def _show_waiting(self, message: str) -> None:
        reds = self.session.capacitor_reds
        self._state.update(status=Status.RED if reds else Status.NONE, message=". ".join([*reds, message]))

    def preview(self, frame: Frame) -> None:
        """Adjusting the camera: the picture, and the print of a capacitor that is held or laid anywhere."""
        text, shown, picture = self._read_close(frame)
        found, overlays = [], []
        seen = self._count_loose(frame)
        if seen:
            found.append(f"Capacitors in view: {words(seen)}")
            overlays = self._loose_marks(seen)
        if shown:
            found.append(f"Label: {text}")
        message = ". ".join([*found, "This is a test. Press Start checking for the real check"]
                            if found else ["Adjust the camera, then press Start checking"])
        self._state.update(scene=Scene.EMPTY, status=Status.NONE, count=None, label=None, verdict=None,
                           last_capacitor=shown, message=message)
        self._publish(frame, overlays, picture, text)

    def _read_close(self, frame: Frame) -> tuple:
        """(text, reading, zoomed picture) of a capacitor lying anywhere. Status NONE: it is never a Green result."""
        read, picture = self._close_up.show(frame.image) if self._close_up else (None, None)
        if not read:
            return "Reading", None, picture
        text = ", ".join(filter(None, [f"{read.rating} {read.unit}", read.voltage]))
        return text, CapacitorRead(0, Status.NONE, read.rating, read.confidence, 0, 0, _TEST, (0, 0, 0, 0),
                                   read), picture

    def stopped(self, frame: Frame) -> None:
        """Detection is switched off on the page: the picture only."""
        self._state.update(scene=Scene.EMPTY, status=Status.NONE, count=None, label=None, verdict=None,
                           last_capacitor=None, message="Detection is off. Press Start detecting")
        self._loose_seen = None
        self._publish(frame, [])

    def _count_loose(self, frame: Frame):
        """(standing, lying) in a box that is far from full, or None. For looking only, never a result."""
        if self._loose and time.monotonic() - self._loose_time > .2:  # more often would slow the video
            self._loose_seen, self._loose_time = self._loose.update(frame.image), time.monotonic()
        return self._loose_seen if self._loose_seen and sum(self._loose_seen) else None

    def _loose_marks(self, seen) -> list:
        return [*self._loose.overlays(), Overlay("text", ((60, 160),), Status.NONE, f"Capacitors: {words(seen)}")]

    def interrupted(self) -> None:
        """The video stopped and has started again."""
        self.session.interrupt()
        self._scenes.reset()
        self._capacitors.reset()
        self._scene, self._belt_seen = Scene.EMPTY, True
        self._state.update(scene=Scene.EMPTY, count=None, label=None, verdict=None)
        self._show_waiting("The video stopped. This box must be checked by hand")

    def adjusted(self) -> None:
        """Adjusting is over. A run that had already begun cannot be Green any more."""
        begun = self.session.capacitors_read > 0
        if self._close_up:
            self._close_up.reset()
        self._state.update(last_capacitor=None)
        self.interrupted()
        if not begun:
            self.session.restart()
            self._state.update(status=Status.NONE, message="Ready")

    def _read_capacitors(self, frame: Frame):
        for read in self._capacitors.update(frame) or []:
            if self.session.capacitors_read == 0:  # first of a new run: clear the finished box
                self._state.update(verdict=None, label=None)
            status, reason = self.session.add_capacitor(read)
            reds = self.session.capacitor_reds
            judged = dataclasses.replace(read, status=status, reason=reason)  # against the run, not alone
            self._state.update(
                last_capacitor=judged, count=None,
                status=Status.RED if reds else status,  # one wrong capacitor makes the whole run Red
                message=". ".join(reds) if reds else reason,
                run_rating=self.session.run_rating, capacitors_read=self.session.capacitors_read)
        return self._capacitors.overlays()

    def _count_lids(self, frame: Frame):
        if self._counter is None:
            reds = self.session.capacitor_reds
            self._state.update(status=Status.RED if reds else Status.AMBER,
                               message=". ".join([*reds, "Counting model not trained"]))
            return []
        result = self._counter.update(frame)
        if result is not None:
            self.session.add_count(result)
            kept, reds = self.session.count, self.session.capacitor_reds
            if kept.count < 25:  # too few for the pattern of a full box
                seen = self._count_loose(frame)
                text, shown, picture = self._read_close(frame)  # a label can be clear while the count is not
                self._inset = picture, text
                last = self._state.snapshot()["last_capacitor"]
                if last is None or last["reason"] == _TEST:  # a real reading stays
                    self._state.update(last_capacitor=shown)
                counted = f"Capacitors in the box: {words(seen)}" if seen else "The capacitor tops are not clear"
                self._state.update(count=dataclasses.replace(kept, count=sum(seen)) if seen else kept,
                                   status=Status.RED if reds else kept.status,
                                   message=". ".join([f"{counted}. A full box has 50",
                                                      *([f"Label: {text}"] if shown else []), *reds]))
                return self._loose_marks(seen) if seen else self._counter.overlays()
            self._state.update(count=kept, status=Status.RED if reds else kept.status,
                               message=". ".join([*reds, kept.reason]))
        return self._counter.overlays()

    def _read_sticker(self, frame: Frame):
        if self._label_done:
            return self._stickers.overlays()
        if self._scenes.beside:  # the print of a capacitor beside the box is not a second sticker
            frame = dataclasses.replace(frame, image=frame.image.copy())
            for x, y, w, h in self._scenes.beside:
                frame.image[y:y + h, x:x + w] = 128
        label, overlays = self._stickers.update(frame), self._stickers.overlays()
        if label and self._scenes.cut_off and (label.status is Status.RED or
                                               label.status is Status.GREEN and _at_the_edge(overlays, frame.image)):
            self._stickers.reset()  # the rest of the sticker can still come into view
            return overlays
        self._judge_label(label)
        return overlays

    def _judge_label(self, label) -> None:
        if label is None:
            return
        self._label_done = True
        verdict = self.session.add_label(label)
        if verdict is None:
            reds = self.session.capacitor_reds
            self._state.update(
                label=label, status=Status.RED if reds else Status.AMBER,
                message=". ".join([*reds, "Box was not counted. Show the open box, then the closed box"]))
        else:
            self._state.add_verdict(verdict)
            self._state.update(
                label=label, verdict=verdict, status=verdict.status,
                message=". ".join(verdict.reasons), run_rating=None, capacitors_read=0)

    def _publish(self, frame: Frame, overlays, inset: Optional[np.ndarray] = None, caption: str = "") -> None:
        self._marks = overlays, inset, caption
        if not self._smooth:
            self.show(frame)

    def show_all(self, video) -> None:
        """Shows every new picture with the newest marks, so the video does not wait for the counting."""
        self._smooth = True
        try:
            for frame in video.frames():
                self.show(frame)
        except SourceError:
            pass  # the main loop gets the same error and reports it
        finally:
            self._smooth = False

    def show(self, frame: Frame) -> None:
        overlays, inset, caption = self._marks
        picture = draw(frame.image, overlays, self._cfg["web"]["video_width"])
        if inset is not None:
            add_inset(picture, inset, caption)
        ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            self._state.set_frame(jpeg.tobytes())
        now = time.monotonic()
        if self._last_time is not None and now > self._last_time:
            self._fps = 0.9 * self._fps + 0.1 / (now - self._last_time)
        self._last_time = now
        self._state.update(fps=round(self._fps, 1))


def build(cfg: dict, state: AppState) -> Pipeline:
    from capqc.capacitor_reader import CapacitorReader
    from capqc.circle_lids import CircleLidDetector
    from capqc.close_up import CloseUp, CloseUpReader
    from capqc.lid_counter import LidCounter
    from capqc.lying import find_lying
    from capqc.ocr_engine import BackupReader, PrimaryReader
    from capqc.sticker_reader import StickerReader
    from capqc.trained_lids import TrainedLids

    primary, backup = PrimaryReader(cfg["capacitor"]["reader"]), BackupReader()
    # The backup loads on its first read. Done here, or the first unclear capacitor stops the app for 1 to 2 s.
    backup.read_line(np.full((48, 320, 3), 255, np.uint8))
    try:
        # Without a trained model the round white tops are found directly.
        trained = Path(cfg["lids"]["model"]).is_file()
        lids = TrainedLids(cfg) if trained else CircleLidDetector(cfg["box"]["rows"], cfg["box"]["cols"])
        counter = LidCounter(cfg, lids)
    except ModelMissing as error:
        log.warning("%s", error)
        counter = None
        state.update(error=str(error))
    loose = LooseCounter(lids.loose, find_lying) if trained and counter else None
    return Pipeline(cfg, state, CapacitorReader(cfg, primary, backup, rating_net=rating_net.load(cfg)), counter, StickerReader(cfg, primary, backup),
                    # Its own reader: it runs beside the main loop.
                    close_up=CloseUpReader(CloseUp(cfg, *[PrimaryReader(cfg["capacitor"]["reader"])] * 2)), loose=loose)


def _live(source: str) -> bool:
    """A camera that can come back, not a file that ends."""
    return source.split(":")[0] in ("phone", "webcam")


def run(cfg: dict, state: AppState, source: str, stop: threading.Event,
        camera: Optional[Camera] = None) -> None:
    from capqc.capture import open_source

    state.update(message="Loading the reading models")
    pipeline = build(cfg, state)
    model_error = state.snapshot()["error"]
    started = adjusted = False
    while not stop.is_set():
        try:
            if camera:
                cfg["capture"]["zoom"] = camera.zoom
            zoom = cfg["capture"]["zoom"]
            video = open_source(source, cfg)
            shower = threading.Thread(target=pipeline.show_all, args=(video,), daemon=True)
            try:
                if started:
                    pipeline.interrupted()
                else:
                    state.update(message="Ready")
                if camera:
                    shower.start()
                for frame in video.frames():
                    if stop.is_set():
                        return
                    state.update(error=model_error)
                    if camera and camera.zoom != zoom:
                        break
                    if camera and not camera.detecting:
                        pipeline.stopped(frame)
                        adjusted = True
                        continue
                    if camera and camera.adjusting:
                        pipeline.preview(frame)
                        adjusted = True
                        continue
                    if adjusted:
                        pipeline.adjusted()
                        adjusted = False
                    started = True
                    pipeline.step(frame)
            finally:
                video.close()
                if shower.ident:
                    shower.join(timeout=5)
            if camera and camera.zoom != zoom:
                continue
            if not _live(source):
                state.update(message="The video has ended")
                return
            raise SourceError("The camera video has stopped")
        except SourceError as error:
            log.error("%s", error)
            state.update(error=str(error), status=Status.NONE)
            if not _live(source):
                return
            state.update(message=f"Waiting for the {source.split(':')[0]}")
            stop.wait(_RETRY_SECONDS)


def _guarded(cfg: dict, state: AppState, source: str, stop: threading.Event,
             camera: Optional[Camera] = None) -> None:
    try:
        run(cfg, state, source, stop, camera)
    except Exception as error:  # a silent dead thread would leave an old Green on the screen
        log.exception("The app has stopped")
        state.update(error=f"The app has stopped: {error}", status=Status.NONE)


def main() -> None:
    import uvicorn
    from capqc.web import create_app

    parser = argparse.ArgumentParser(description="Capacitor QC, live")
    parser.add_argument("--config", help="settings file, default config/config.yaml")
    parser.add_argument("--source", help='"phone", "webcam" ("webcam:1" for the second one), '
                                         'or a video or image file. Default: capture.source')
    parser.add_argument("--fast", action="store_true",
                        help="phone camera at 120 pictures a second: less blur of moving items, darker picture")
    parser.add_argument("--light", action="store_true", help="switch the phone's light on")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    if args.fast:
        cfg["capture"].update(fps=120, high_speed=True)
    if args.light:
        cfg["capture"]["torch"] = True
    state = AppState()
    stop = threading.Event()
    source = args.source or cfg["capture"]["source"]
    camera = Camera(cfg["capture"]["zoom"]) if _live(source) else None
    app = create_app(state)
    if camera:
        add_camera_routes(app, camera)
    worker = threading.Thread(target=_guarded, args=(cfg, state, source, stop, camera), daemon=True)
    worker.start()
    print(f"Open http://{cfg['web']['host']}:{cfg['web']['port']} in the browser. Ctrl+C stops.")
    try:
        uvicorn.run(app, host=cfg["web"]["host"], port=cfg["web"]["port"],
                    log_level="warning", timeout_graceful_shutdown=2)
    finally:
        stop.set()
        worker.join(timeout=5)


if __name__ == "__main__":
    main()
