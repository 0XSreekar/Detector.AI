"""Finds one capacitor anywhere in the picture, zooms in on its print and reads the rating.

For the Adjust view only: held in a hand or lying on a box. It never changes the result of a box.
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
import re
import threading
import time
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

from capqc.lying import find_lying
from capqc.contracts import ParsedCapacitor, TextLine, TextReader
from capqc.rating_parser import parse_capacitor

log = logging.getLogger(__name__)
_TILE = 1280            # small print is lost if the whole 4K picture is searched at once
_STEPS = 1100, 900      # a tile edge can cut a print, so each look uses the other step
_SIDE = 960                # the zoomed picture
_TRIES = 4
_AGREE = 3                 # the same rating this many times in a row
_REST = 1.0                # seconds without a look after a miss or an agreed reading, because looking slows the video
_RATING = 1.05, -.25, 1.72, -.03   # left, top, right, bottom of "2.50 MFD", in widths of the word CAPACITORS
_VOLTAGE = (1.70, -.32, 2.14, -.04), (1.74, -.26, 2.12, -.03)  # and of "440", two cuts that must agree
_FULL = re.compile(r"[0-9]{1,2}\.[0-9]{2} ?MFD", re.IGNORECASE)
_MISSES = 2                # then the old reading goes away
# The print has "2.00 MFD 440" on one line and "VAC" under it.
_VOLTS = re.compile(r"MFD\W*([0-9]{3})(?![0-9])|^([0-9]{3})$", re.IGNORECASE)
_OURS = re.compile(r"AMCAP|CAPACITOR|MFD|2993|SH-?MPP", re.IGNORECASE)
Spot = Tuple[float, float, float, float]  # centre x, y, side, angle in degrees


def _spot(line: TextLine, x: int, y: int) -> Tuple[float, Spot]:
    """How long and thin the line is, and the square around it that holds the whole print."""
    a, b, c, d = line.polygon
    along, across = ((b - a) + (c - d)) / 2, ((d - a) + (c - b)) / 2
    if np.hypot(*across) > np.hypot(*along):
        along, across = across, along
    length, height = float(np.hypot(*along)), float(np.hypot(*across))
    cx, cy = line.polygon.mean(0)
    return length / max(height, 1.0), (cx + x, cy + y, 1.5 * length, float(np.degrees(np.arctan2(along[1], along[0]))))


def _volts(lines: List[TextLine]) -> Optional[str]:
    if not any("VAC" in line.text.upper() for line in lines):
        return None
    found = {a or b for line in lines for a, b in _VOLTS.findall(line.text)}
    return f"{found.pop()} VAC" if len(found) == 1 else None


def _at(picture: np.ndarray, word: np.ndarray, zone: tuple) -> np.ndarray:
    """A part of the print, by its place next to the word CAPACITORS. All types have the same layout."""
    x0, y0, x1, y1 = zone
    along, down = word[1] - word[0], (word[3] - word[0]) / np.linalg.norm(word[3] - word[0])
    down = down * np.linalg.norm(along)
    corners = np.float32([word[0] + x * along + y * down for x, y in ((x0, y0), (x1, y0), (x0, y1))])
    width, height = round(250 * (x1 - x0)), round(250 * (y1 - y0))
    turn = cv2.getAffineTransform(corners, np.float32([(0, 0), (width, 0), (0, height)]))
    return cv2.warpAffine(picture, turn, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def zoomed(image: np.ndarray, spot: Spot) -> np.ndarray:
    x, y, side, angle = spot
    turn = cv2.getRotationMatrix2D((x, y), angle, _SIDE / side)
    turn[:, 2] += _SIDE / 2 - np.array([x, y])
    return cv2.warpAffine(image, turn, (_SIDE, _SIDE), flags=cv2.INTER_CUBIC)


class CloseUp:
    def __init__(self, cfg: dict, finder: TextReader, reader: TextReader) -> None:
        self._ratings, self._least = cfg["ratings"], cfg["capacitor"]["min_confidence"]
        self._finder, self._reader = finder, reader
        self._last: Optional[Spot] = None
        self._steps = itertools.cycle(_STEPS)

    def look(self, image: np.ndarray) -> Tuple[Optional[ParsedCapacitor], Optional[np.ndarray]]:
        """The print and the zoomed picture. Without a clear rating the print is None."""
        if self._last:
            found = self._read(image, self._last)
            if found[0]:
                return found
        self._last, best = None, None
        bodies = (body[:2] + body[2:3] + body[4:] for body in find_lying(image, []))
        for spot in itertools.chain(bodies, self._search(image)):
            found = self._read(image, spot)
            if found[0]:
                self._last = spot
                return found
            best = best if best is not None else found[1]
        return None, best

    def _search(self, image: np.ndarray) -> Iterator[Spot]:
        """Long lines of text. Where a word of our print is seen they come at once, the others at the end."""
        height, width = image.shape[:2]
        step, others = next(self._steps), []
        for y in range(0, max(1, height - _TILE + step), step):
            for x in range(0, max(1, width - _TILE + step), step):
                lines = self._finder.read(image[y:y + _TILE, x:x + _TILE])
                spots = sorted((_spot(line, x, y) for line in lines), key=lambda s: -s[0])
                spots = [spot for ratio, spot in spots if ratio > 4 and spot[2] > 120]
                if any(_OURS.search(line.text) for line in lines):
                    yield from spots[:_TRIES]
                else:
                    others += spots[:1]
        yield from others[:_TRIES]

    def _read(self, image: np.ndarray, spot: Spot) -> Tuple[Optional[ParsedCapacitor], Optional[np.ndarray]]:
        picture = None
        for half in (0, 180):  # the print can be upside down
            picture = zoomed(image, (*spot[:3], spot[3] + half))
            lines = self._reader.read(picture)
            read = parse_capacitor(lines)
            if not read.rating:  # the reader often skips the big rating or drops its dot, so read that place alone
                for word in (line for line in lines if line.text.upper() == "CAPACITORS"):
                    parts = [_at(picture, word.polygon, zone) for zone in (_RATING, *_VOLTAGE)]
                    rating, *volts = [self._reader.read_line(part) for part in parts]
                    if rating and _FULL.fullmatch(rating.text):
                        volts = {v.text if v and v.confidence >= .9 else "" for v in volts}
                        volts = volts.pop() if len(volts) == 1 else ""
                        near = parse_capacitor([*lines, rating])
                        read = dataclasses.replace(near, voltage=f"{volts} VAC" if re.fullmatch("[0-9]{3}", volts)
                                                   else None, confidence=rating.confidence)
            if read.rating in self._ratings and read.confidence >= self._least:
                return dataclasses.replace(read, voltage=read.voltage or _volts(lines)), picture
        return None, picture


class CloseUpReader:
    """Reads the newest picture in the background, so the video stays smooth."""

    def __init__(self, close_up: CloseUp) -> None:
        self._close_up = close_up
        self._busy = threading.Lock()
        self._next = 0.0
        self.reset()

    def reset(self) -> None:
        self._votes = self._misses = 0
        self._seen: Optional[ParsedCapacitor] = None
        self.result: Tuple[Optional[ParsedCapacitor], Optional[np.ndarray]] = (None, None)

    def show(self, image: np.ndarray) -> Tuple[Optional[ParsedCapacitor], Optional[np.ndarray]]:
        """Starts a read if none is running, and gives the last agreed one with its zoomed picture."""
        if time.monotonic() >= self._next and self._busy.acquire(blocking=False):
            threading.Thread(target=self._work, args=(image,), daemon=True).start()
        return self.result

    def _work(self, image: np.ndarray) -> None:
        try:
            read, picture = self._close_up.look(image)
            self.add(read, picture)
            if read is None or self.result[0]:  # nothing there, or already read: look again a little later
                self._next = time.monotonic() + _REST
        except Exception:
            log.exception("The close-up was not read")
        finally:
            self._busy.release()

    def add(self, read: Optional[ParsedCapacitor], picture: Optional[np.ndarray]) -> None:
        if read is None:
            self._misses += 1
            if self._misses >= _MISSES:
                self.reset()
            return
        self._misses = 0
        same = self._seen is not None and self._seen.rating == read.rating
        self._votes = self._votes + 1 if same else 1
        # The volts are small print. Keep them while the same capacitor lies there.
        self._seen = dataclasses.replace(read, voltage=read.voltage or (self._seen.voltage if same else None))
        self.result = (self._seen, picture) if self._votes >= _AGREE else (None, picture)
