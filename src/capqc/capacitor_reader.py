"""Finds each white capacitor on the dark belt, follows it, reads its rating with the fixed-spot method and votes."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from capqc.contracts import CapacitorRead, Frame, Overlay, ParsedCapacitor, Status, TextLine, TextReader
from capqc.ocr_engine import PrimaryReader
from capqc.rating_parser import parse_capacitor

FIND_SIZE = 1000  # long side of the picture used for finding, the sizes below belong to it
CLOSE = np.ones((9, 9), np.uint8)
OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))  # removes the white wires
LENGTH_TOLERANCE = 0.97  # the outline is measured on a small picture, so a length is right within about 3%
MARK = re.compile(r"(?<![0-9])5\s?%")
PRINT_LINES = 3  # fewer lines than this is not a printed side
DISAGREE = "Readers disagree"

Zone = Tuple[float, float, float, float]  # left, top, right, bottom as shares of the body


@dataclass(frozen=True)
class _Body:
    center: np.ndarray
    length: float
    width: float
    angle: float  # of the long side, degrees. Which way is up is not known from the outline
    corners: np.ndarray


@dataclass
class _Track:
    id: int
    body: _Body
    seen_at: float
    velocity: np.ndarray  # pixels per second
    missed: int = 0
    new: bool = True  # seen once, so its speed is not known yet
    heading: Optional[float] = None  # angle at which the print is upright
    zone: Optional[Zone] = None
    votes: List[Tuple[Optional[str], float]] = field(default_factory=list)
    doubt: str = ""
    used_backup: bool = False
    details: ParsedCapacitor = field(default_factory=ParsedCapacitor)
    result: Optional[CapacitorRead] = None


class CapacitorReader:
    def __init__(self, cfg: dict, primary: TextReader, backup: TextReader, finder: Optional[TextReader] = None) -> None:
        self._cfg = cfg["capacitor"]
        self._ratings = cfg["ratings"]
        self._primary = primary
        self._backup = backup
        self._finder = finder or PrimaryReader(self._cfg["finder"])
        self._next_id = 1
        self.reset()

    def reset(self) -> None:
        self._tracks: List[_Track] = []
        self._belt = np.zeros(2)  # last measured speed. Everything on the belt moves together

    def update(self, frame: Frame) -> List[CapacitorRead]:
        self._follow(self._find(frame.image), frame.timestamp)
        results = []
        searched = False
        for track in self._tracks:
            if track.result is None:
                if track.missed == 0 and track.new:
                    continue  # the first read is slow. Without the speed the capacitor would be lost after it
                if track.missed == 0:
                    if track.zone is None:
                        if searched:
                            continue  # one slow search per frame, so the others are not lost meanwhile
                        searched = True
                    self._read(track, frame.image)
                    self._decide(track)
                elif track.missed >= self._cfg["lost_after_frames"]:
                    self._finish(track, Status.AMBER, None, "Left the view before it was read")
                if track.result is not None:
                    results.append(track.result)
        self._tracks = [t for t in self._tracks if t.missed < self._cfg["lost_after_frames"]]
        return results

    def overlays(self) -> List[Overlay]:
        drawn = []
        for track in self._tracks:
            if track.missed:
                continue
            points = tuple((int(x), int(y)) for x, y in track.body.corners)
            result = track.result
            status = result.status if result else Status.NONE
            text = (result.rating or result.reason) if result else "Reading"
            drawn.append(Overlay("polygon", points, status))
            drawn.append(Overlay("text", (min(points, key=lambda p: p[1]),), status, text))
        return drawn

    # Find

    def _find(self, image: np.ndarray) -> List[_Body]:
        scale = FIND_SIZE / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, self._cfg["white_min_value"]), (180, self._cfg["white_max_saturation"], 255))
        white = cv2.morphologyEx(cv2.morphologyEx(white, cv2.MORPH_CLOSE, CLOSE), cv2.MORPH_OPEN, OPEN)
        height, width = white.shape
        bodies = []
        for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue  # cut off by the edge
            rect = cv2.minAreaRect(contour)
            (center, (length, thick), angle) = rect
            if length < thick:
                length, thick, angle = thick, length, angle + 90
            if thick and self._cfg["aspect_min"] <= length / thick <= self._cfg["aspect_max"]:
                corners = cv2.boxPoints(rect) / scale
                bodies.append(_Body(np.array(center) / scale, length / scale, thick / scale, angle, corners))
        return bodies

    # Track

    def _follow(self, bodies: List[_Body], now: float) -> None:
        pairs = []
        for t, track in enumerate(self._tracks):
            expected = track.body.center + track.velocity * (now - track.seen_at)
            for b, body in enumerate(bodies):
                distance = float(np.linalg.norm(body.center - expected))
                if distance < max(body.length, track.body.length):
                    pairs.append((distance, t, b))
        free_tracks, free_bodies = set(range(len(self._tracks))), set(range(len(bodies)))
        for _, t, b in sorted(pairs):
            if t in free_tracks and b in free_bodies:
                free_tracks.remove(t)
                free_bodies.remove(b)
                track, body = self._tracks[t], bodies[b]
                if now > track.seen_at:
                    track.velocity = self._belt = (body.center - track.body.center) / (now - track.seen_at)
                track.body, track.seen_at, track.missed, track.new = body, now, 0, False
        for t in free_tracks:
            self._tracks[t].missed += 1
        for b in sorted(free_bodies):
            self._tracks.append(_Track(self._next_id, bodies[b], now, self._belt))
            self._next_id += 1

    # Read

    def _cut(self, image: np.ndarray, body: _Body, angle: float) -> np.ndarray:
        """The body alone, turned to `angle` and scaled to the reading length."""
        scale = self._cfg["read_length_px"] / body.length
        size = (self._cfg["read_length_px"], round(body.width * scale))
        turn = cv2.getRotationMatrix2D(tuple(body.center), angle, scale)
        turn[:, 2] += np.array(size) / 2 - body.center
        return cv2.warpAffine(image, turn, size, flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

    def _read(self, track: _Track, image: np.ndarray) -> None:
        """Adds one vote. No rating, or any doubt about it, is an empty vote."""
        body = track.body
        if body.length < self._cfg["min_length_px"] * LENGTH_TOLERANCE:
            track.doubt = "Too small in the picture"
            track.votes.append((None, 0.0))
            return
        angle = body.angle
        if track.heading is not None and math.cos(math.radians(angle - track.heading)) < 0:
            angle += 180
        if track.zone is not None:
            cut = self._cut(image, body, angle)
            rating, confidence = self._read_zone(track, cut, track.zone)
            if rating is not None:
                track.heading = angle
                track.votes.append((rating, confidence))
                return
            if track.doubt == DISAGREE:  # a clear contradiction, so no second try in the same frame
                track.votes.append((None, 0.0))
                return
        track.zone = None
        doubt = "Print not visible"
        best: Tuple[float, float, List[TextLine]] = (0.0, angle, [])
        for way in (angle, angle + 180) if track.heading is None else (angle,):
            lines = self._finder.read(self._cut(image, body, way))
            best = max(best, (sum(line.confidence for line in lines), way, lines), key=lambda found: found[0])
            if self._read_above_mark(track, image, way, lines):
                return
            doubt = track.doubt or doubt
            if doubt == DISAGREE:
                break
        _, way, lines = best
        if len(lines) >= PRINT_LINES and doubt != DISAGREE:  # there is print, but the fast finder missed the mark
            if self._read_above_mark(track, image, way, self._primary.read(self._cut(image, body, way))):
                return
            doubt = track.doubt or "Print unclear"
        track.doubt = doubt
        track.votes.append((None, 0.0))

    def _read_above_mark(self, track: _Track, image: np.ndarray, way: float, lines: List[TextLine]) -> bool:
        track.doubt = ""
        mark = next((line for line in lines if MARK.search(line.text)), None)
        if mark is None:
            return False
        cut = self._cut(image, track.body, way)
        zone = _zone_above(mark, cut.shape)
        rating, confidence = self._read_zone(track, cut, zone)
        if rating is None:
            return False
        track.heading, track.zone, track.details = way, zone, parse_capacitor(lines)
        track.votes.append((rating, confidence))
        return True

    def _read_zone(self, track: _Track, cut: np.ndarray, zone: Zone) -> Tuple[Optional[str], float]:
        height, width = cut.shape[:2]
        left, top, right, bottom = zone
        spot = cut[round(top * height) : round(bottom * height), round(left * width) : round(right * width)]
        track.doubt = "Print unclear"
        if spot.size == 0:
            return None, 0.0
        limit = self._cfg["min_confidence"]
        first = _parse(self._primary.read_line(spot))
        before = {rating for rating, _ in track.votes if rating is not None}
        if first.rating is not None and first.confidence >= limit and before <= {first.rating}:
            return first.rating, first.confidence
        second = _parse(self._backup.read_line(spot))
        track.used_backup = True
        if second.rating is not None and second.confidence >= limit and first.rating in (None, second.rating):
            return second.rating, second.confidence
        if first.decimal_unclear:
            track.doubt = "Decimal point unclear"
        elif first.rating is not None and second.rating is not None:
            track.doubt = DISAGREE
        return None, 0.0

    # Vote

    def _decide(self, track: _Track) -> None:
        ratings = Counter(rating for rating, _ in track.votes if rating is not None)
        rating, votes = ratings.most_common(1)[0] if ratings else (None, 0)
        if votes >= self._cfg["agree"]:
            known = rating in self._ratings
            self._finish(track, Status.GREEN if known else Status.RED, rating, "Rating read" if known else "Unknown rating")
        elif len(track.votes) >= self._cfg["frames"]:
            self._finish(track, Status.AMBER, None, "Frames disagree" if len(ratings) > 1 else track.doubt)

    def _finish(self, track: _Track, status: Status, rating: Optional[str], reason: str) -> None:
        ratings = Counter(r for r, _ in track.votes if r is not None)
        x, y, w, h = cv2.boundingRect(track.body.corners.astype(np.float32))
        track.result = CapacitorRead(
            track_id=track.id,
            status=status,
            rating=rating,
            confidence=min((c for r, c in track.votes if r == rating and r is not None), default=0.0),
            votes=max(ratings.values(), default=0),
            frames=len(track.votes),
            reason=reason,
            box=(x, y, w, h),
            details=track.details,
            used_backup=track.used_backup,
        )


def _parse(line: Optional[TextLine]) -> ParsedCapacitor:
    return parse_capacitor([line] if line else [])


def _zone_above(mark: TextLine, shape: Tuple[int, ...]) -> Zone:
    """The rating is printed directly above the 5% mark."""
    height, width = shape[:2]
    x0, y0 = mark.polygon.min(axis=0)
    x1, y1 = mark.polygon.max(axis=0)
    w, h, cx = x1 - x0, y1 - y0, (x0 + x1) / 2
    zone = ((cx - 0.98 * w) / width, (y0 - 1.75 * h) / height, (cx + 0.98 * w) / width, (y0 + 0.12 * h) / height)
    return tuple(float(min(1.0, max(0.0, share))) for share in zone)
