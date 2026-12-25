"""Finds each white capacitor on the dark belt, follows it, reads its rating with the fixed-spot method and votes."""
from __future__ import annotations

import base64
import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from capqc.contracts import CapacitorRead, Frame, Overlay, ParsedCapacitor, Status, TextLine, TextReader
from capqc.ocr_engine import PrimaryReader
from capqc.rating_net import UNREADABLE, Evidence
from capqc.rating_parser import parse_capacitor

FIND_SIZE = 1000  # long side of the picture used for finding, the sizes below belong to it
CLOSE = np.ones((9, 9), np.uint8)
OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))  # removes the white wires
LENGTH_TOLERANCE = 0.97  # the outline is measured on a small picture, so a length is right within about 3%
MARK = re.compile(r"(?<![0-9])5\s?%")
PRINT_LINES = 3  # fewer lines than this is not a printed side
DISAGREE = "Readers disagree"
TOUCHING = "Capacitors are touching"
DAMAGED = "Rating is damaged, covered or not ours"
UNKNOWN = "Unknown rating, look again"
AFTER_DISAGREE = 20  # pictures of evidence required after a contradiction
RECHECK_EVERY = 5  # unreadable pictures before trying both headings again
SLOW_EVERY = 3  # pictures. With `find`, at most one slow search in this many
FINAL = (DISAGREE, DAMAGED)
AREA_BY_LENGTH = 0.44  # one capacitor covers 0.44 x length x length, and
AREA_BY_RADIUS = 8.5  # 8.5 x radius x radius of the largest circle inside it. Measured on our photos

# How the ratings look in the AMCAP print: the average ink of our 10 rating photos, lined up on "MFD". One 26 x 52 picture
# (values 0 to 15) for the digits of each rating in SHAPE_RATINGS, and below them one for "MFD".
SHAPE_RATINGS = ("2.00", "2.25", "2.50", "3.15", "4.00")
SHAPE_ROWS, SHAPE_COLS = 26, 52
SHAPE_SCALES = (1.7, 1.8, 1.9)  # pixels of the cut-out body for one pixel of a shape
MAX_DIFFERENCE = 0.30  # missing or extra ink, share of full ink. Clean prints 0.06 to 0.25, another rating 0.36 or more
_SHAPES = cv2.imdecode(
    np.frombuffer(
        base64.b64decode(
            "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"
        ),
        np.uint8,
    ),
    cv2.IMREAD_GRAYSCALE,
).astype(np.float32).reshape(-1, SHAPE_ROWS, SHAPE_COLS)  # fmt: skip

Zone = Tuple[float, float, float, float]  # left, top, right, bottom as shares of the body
RatingNet = Callable[[np.ndarray], Optional[Tuple[str, float]]]


@dataclass(frozen=True)
class _Body:
    center: np.ndarray
    length: float
    width: float
    angle: float  # of the long side, degrees. Which way is up is not known from the outline
    corners: np.ndarray
    area: float
    touching: bool = False  # several capacitors in one shape. Never read
    dim: bool = False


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
    normal_ratings: Set[str] = field(default_factory=set)  # confirmed text readings
    evidence: Optional[Evidence] = None
    check_heading_at: int = RECHECK_EVERY  # counted in pictures added to this Evidence
    last_cut: Optional[np.ndarray] = None  # most recent upright picture added to Evidence
    doubt: str = ""
    last_doubt: str = ""
    contradiction: bool = False  # a later clear picture does not cancel the need for twice the votes
    used_backup: bool = False
    detailed: bool = False  # the text finder has had its one look for voltage, tolerance and date
    details: ParsedCapacitor = field(default_factory=ParsedCapacitor)
    result: Optional[CapacitorRead] = None


class CapacitorReader:
    def __init__(
        self,
        cfg: dict,
        primary: TextReader,
        backup: TextReader,
        finder: Optional[TextReader] = None,
        rating_net: Optional[RatingNet] = None,
    ) -> None:
        self._cfg = cfg["capacitor"]
        self._give_up = self._cfg.get("give_up_frames")
        self._ratings = self._cfg["ratings"] if "ratings" in self._cfg else cfg["ratings"]
        self._rating_net = rating_net
        self._locate = getattr(rating_net, "find", None)  # heading and zone in a few ms, also on blur
        look = getattr(rating_net, "look", None) if callable(self._locate) else None
        self._look = look if callable(look) else None
        self._primary = primary
        self._backup = backup
        self._finder = finder or PrimaryReader(self._cfg["finder"])
        self._next_id = 1
        self.reset()

    def reset(self) -> None:
        self._tracks: List[_Track] = []
        self._belt = np.zeros(2)  # last measured speed. Everything on the belt moves together
        self._one = 0.0  # area of the last capacitor that was read
        self._picture = 0
        self._slow_at = -SLOW_EVERY  # picture of the last slow search next to `find`

    def update(self, frame: Frame) -> List[CapacitorRead]:
        self._picture += 1
        self._follow(self._find(frame.image), frame.timestamp)
        results = []
        searched = False
        tracks = self._tracks
        if self._give_up is not None and len(tracks) > 1:
            # A blank capacitor must not take every slow search while the next one goes by.
            tracks = sorted(tracks, key=lambda t: len(t.votes))
        for track in tracks:
            if track.result is None:
                if track.missed == 0 and track.new:
                    continue  # the first read is slow. Without the speed the capacitor would be lost after it
                if track.missed == 0:
                    if track.zone is None and not track.body.touching and self._locate is None:
                        if searched:
                            continue  # one slow search per frame, so the others are not lost meanwhile
                        searched = True
                    seen = len(track.votes)
                    self._read(track, frame.image)
                    if len(track.votes) > seen:  # a skipped slow search is no vote
                        self._decide(track)
                elif track.missed >= self._cfg["lost_after_frames"] and not track.body.touching:
                    self._finish(track, Status.AMBER, None, track.last_doubt or "Left the view before it was read")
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
        limit = self._white_limit(small, hsv)
        if limit is None:
            return []
        raw = self._white(hsv, limit)
        white = self._outline(raw)
        height, width = white.shape
        bodies = []
        for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue  # cut off by the edge
            # Closing can join spots or petals. Check the original white inside the outline before
            # counting even a touching group. On small bodies the print hardly survives the reduction.
            inside = cv2.drawContours(np.zeros((h, w), np.uint8), [contour], -1, 255, -1, offset=(-x, -y))
            coverage = cv2.mean(raw[y : y + h, x : x + w], mask=inside)[0] / 255
            if coverage < (0.94 if max(w, h) < 100 else 0.80):
                continue
            rect = cv2.minAreaRect(contour)
            (center, (length, thick), angle) = rect
            if length < thick:
                length, thick, angle = thick, length, angle + 90
            if not thick:
                continue
            area = cv2.contourArea(contour) / scale**2
            aspect = length / thick
            fill = area * scale**2 / (length * thick)
            touching = self._is_touching(contour, area, aspect, fill, scale, hsv, limit)
            if touching or (fill >= 0.81 and self._cfg["aspect_min"] <= aspect <= self._cfg["aspect_max"]):
                corners = cv2.boxPoints(rect) / scale
                dim = limit < self._cfg["white_min_value"]
                body = _Body(np.array(center) / scale, length / scale, thick / scale, angle, corners, area, touching, dim)
                bodies.append(body)
        return bodies

    def _white_limit(self, small: np.ndarray, hsv: np.ndarray) -> Optional[float]:
        """Measure the belt and the bright neutral parts on the small picture, ignoring isolated highlights."""
        # A dark blue belt can have a high peak channel. Use luminance for the belt.
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        values = cv2.calcHist([gray], [0], None, [256], [0, 256]).cumsum()
        belt = int(values.searchsorted(values[-1] / 2))
        neutral = cv2.inRange(hsv, (0, 0, 0), (180, self._cfg["white_max_saturation"], 255))
        counts = cv2.calcHist([hsv], [2], neutral, [256], [0, 256]).ravel()
        counts[: belt + 20] = 0
        above = counts.cumsum()
        if above[-1] < 500:  # less than the core of even the smallest body after opening
            return None
        bright = int(above.searchsorted(above[-1] - 500, side="right"))
        if bright < belt + 30:
            return None
        # Include the darker half of a shaded body, without lowering the limit for a few lines of ink.
        ceiling = self._cfg["white_min_value"]
        shade = int(above.searchsorted(above[-1] * 0.45))
        paper = shade if shade < min(ceiling, 0.66 * bright) else bright
        return min(ceiling, max(belt + 20, 0.66 * paper))

    def _white(self, hsv: np.ndarray, min_value: float) -> np.ndarray:
        white = cv2.inRange(hsv, (0, 0, min_value), (180, self._cfg["white_max_saturation"], 255))
        # On cardboard most of the supposed white is tinted. Separate the neutral paper before closing gaps.
        neutral = cv2.inRange(hsv, (0, 0, min_value), (180, 40, 255))
        return neutral if cv2.countNonZero(neutral) * 2 < cv2.countNonZero(white) else white

    @staticmethod
    def _outline(white: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(cv2.morphologyEx(white, cv2.MORPH_CLOSE, CLOSE), cv2.MORPH_OPEN, OPEN)

    def _single_in_shade(self, contour: np.ndarray, hsv: np.ndarray, limit: float) -> bool:
        """In weak light the dark side of one capacitor is lost, and the rest has an odd shape. Look again, less strict."""
        softer = self._outline(self._white(hsv, 0.7 * limit))
        middle = cv2.minAreaRect(contour)[0]
        for shape in cv2.findContours(softer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.pointPolygonTest(shape, middle, False) >= 0:
                thick, length = sorted(cv2.minAreaRect(shape)[1])
                fits = self._cfg["aspect_min"] <= length / thick <= self._cfg["aspect_max"]
                return fits and cv2.contourArea(shape) >= 0.75 * length * thick
        return False

    def _is_touching(
        self, contour: np.ndarray, area: float, aspect: float, fill: float, scale: float, hsv: np.ndarray, limit: float
    ) -> bool:
        """Clearly larger than one capacitor, and not the shape of one. `fill` is the share of the rectangle covered."""
        smallest = AREA_BY_LENGTH * self._cfg["min_length_px"] ** 2
        if area < 1.6 * max(smallest, self._one):
            return False
        x, y, w, h = cv2.boundingRect(contour)
        shape = cv2.drawContours(np.zeros((h + 2, w + 2), np.uint8), [contour], -1, 255, -1, offset=(1 - x, 1 - y))
        circle = (cv2.distanceTransform(shape, cv2.DIST_L2, 5).max() / scale) ** 2
        if aspect < self._cfg["aspect_min"]:
            return area >= 1.2 * math.pi * circle  # side by side. A round end is one circle
        if aspect > self._cfg["aspect_max"] or fill < 0.75:
            # end to end, or at an angle
            return area >= 1.2 * AREA_BY_RADIUS * circle and not self._single_in_shade(contour, hsv, limit)
        # shortcut: four in a perfect row look like one, so they are only caught after a first capacitor was read
        return bool(self._one) and area >= 2.5 * self._one

    # Track

    def _follow(self, bodies: List[_Body], now: float) -> None:
        pairs = []
        for t, track in enumerate(self._tracks):
            expected = track.body.center + track.velocity * (now - track.seen_at)
            for b, body in enumerate(bodies):
                distance = float(np.linalg.norm(body.center - expected))
                if body.touching == track.body.touching and distance < max(body.length, track.body.length):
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
            evidence = Evidence() if self._look is not None else None
            self._tracks.append(_Track(self._next_id, bodies[b], now, self._belt, evidence=evidence))
            self._next_id += 1

    # Read

    def _cut(self, image: np.ndarray, body: _Body, angle: float) -> np.ndarray:
        """The body alone, turned to `angle` and scaled to the reading length."""
        scale = self._cfg["read_length_px"] / body.length
        size = (self._cfg["read_length_px"], round(body.width * scale))
        turn = cv2.getRotationMatrix2D(tuple(body.center), angle, scale)
        turn[:, 2] += np.array(size) / 2 - body.center
        cut = cv2.warpAffine(image, turn, size, flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        peak = int(cut.max())
        if 0 < peak < 215:
            cut = cv2.convertScaleAbs(cut, alpha=245 / peak)
        return cut

    def _read(self, track: _Track, image: np.ndarray) -> None:
        """Adds one vote. No rating, or any doubt about it, is an empty vote."""
        body = track.body
        if body.touching:
            track.doubt = TOUCHING
            track.votes.append((None, 0.0))
            return
        if body.length < self._cfg["min_length_px"] * LENGTH_TOLERANCE:
            track.doubt = "Too small in the picture"
            track.votes.append((None, 0.0))
            return
        angle = body.angle
        if track.heading is not None and math.cos(math.radians(angle - track.heading)) < 0:
            angle += 180
        cut = self._cut(image, body, angle)
        if track.zone is not None and track.evidence is not None:
            if not track.normal_ratings and track.evidence.pictures >= track.check_heading_at:
                other = self._cut(image, body, angle + 180)
                sure = self._sure_way({angle: cut, angle + 180: other})
                if sure is not None and sure[0] != angle:
                    # Discard upside-down readings, but keep the frame count and any contradiction.
                    angle, track.zone = sure
                    cut = other
                    track.evidence = Evidence()
                    track.details, track.detailed = ParsedCapacitor(), False
                track.check_heading_at = track.evidence.pictures + RECHECK_EVERY
            self._read_upright(track, cut, angle, track.zone)
            return
        if track.zone is not None:
            rating, confidence = self._read_zone(track, cut, track.zone)
            if rating is not None:
                track.heading = angle
                track.votes.append((rating, confidence))
                return
            if track.doubt in FINAL:  # a clear contradiction, so no second try in the same frame
                track.votes.append((None, 0.0))
                return
        doubt = "Print not visible"
        if self._give_up is not None and track.zone is not None:
            doubt = track.doubt
        tried, track.zone = track.zone is not None, None
        cuts = {angle: cut}
        if self._locate is not None:
            cuts[angle + 180] = self._cut(image, body, angle + 180)
            sure = self._sure_way(cuts)
            if sure is not None:
                if track.evidence is not None:
                    way, zone = sure
                    self._read_upright(track, cuts[way], way, zone)
                else:
                    self._read_found(track, image, body, angle, cuts, *sure)
                return
            if not self._due():
                if tried:
                    track.votes.append((None, 0.0))
                return
        if self._search(track, image, body, angle, cuts, doubt):
            return
        if track.evidence is None and self._rating_net is not None and track.doubt not in FINAL:
            if self._ask(track, [c for w, c in cuts.items() if track.heading is None or w == angle]):
                return
        track.votes.append((None, 0.0))

    def _search(
        self, track: _Track, image: np.ndarray, body: _Body, angle: float, cuts: Dict[float, np.ndarray], doubt: str
    ) -> bool:
        """The mark, then the slow reader. True if this picture has already been counted."""
        best: Tuple[float, float, List[TextLine]] = (0.0, angle, [])
        for way in (angle, angle + 180) if track.heading is None else (angle,):
            if way not in cuts:
                cuts[way] = self._cut(image, body, way)
            lines = self._finder.read(cuts[way])
            best = max(best, (sum(line.confidence for line in lines), way, lines), key=lambda found: found[0])
            if self._read_above_mark(track, cuts[way], way, lines):
                return True
            doubt = track.doubt or doubt
            if doubt in FINAL:
                break
        _, way, lines = best
        if len(lines) >= PRINT_LINES and doubt not in FINAL:  # there is print, but the fast finder missed the mark
            if self._read_above_mark(track, cuts[way], way, self._primary.read(cuts[way])):
                return True
            doubt = track.doubt or "Print unclear"
        track.doubt = doubt
        return False

    def _due(self) -> bool:
        """Takes the turn of the slow search, if it is free."""
        if self._picture - self._slow_at < SLOW_EVERY:
            return False
        self._slow_at = self._picture
        return True

    def _ask(self, track: _Track, cuts: List[np.ndarray]) -> bool:
        """The trained reader's own reading. True if it gave a vote."""
        track.used_backup = True
        answers = [answer for cut in cuts if (answer := self._rating_net(cut)) is not None]
        if len(answers) != 1:
            return False
        rating, confidence = answers[0]
        if rating not in self._ratings:
            track.doubt = UNKNOWN
        elif any(r is not None and r != rating for r, _ in track.votes):
            track.doubt = DISAGREE
        else:
            track.votes.append((rating, confidence))
            return True
        return False

    def _sure_way(self, cuts: Dict[float, np.ndarray]) -> Optional[Tuple[float, Zone]]:
        """The heading and zone from `find`, or None if it is not sure which way is up."""
        found = sorted(((*self._locate(cut), way) for way, cut in cuts.items()), key=lambda f: f[0], reverse=True)
        (upright, zone, way), (other, _, _) = found
        return (way, zone) if upright >= 0.8 and other <= 0.5 else None

    def _read_upright(self, track: _Track, cut: np.ndarray, way: float, zone: Zone) -> None:
        """Keep the heading even when the text is blurred. Count this picture exactly once."""
        track.heading, track.zone, track.last_cut = way, zone, cut
        _, digits = self._look(cut)
        track.evidence.add(digits)
        best = digits.argmax(axis=1)
        rating = None if UNREADABLE in best else f"{best[0]}.{best[1]}{best[2]}"
        sure = float(digits.max(axis=1).min())
        track.votes.append(self._read_zone(track, cut, zone, rating, sure))

    def _read_found(
        self,
        track: _Track,
        image: np.ndarray,
        body: _Body,
        angle: float,
        cuts: Dict[float, np.ndarray],
        way: float,
        zone: Zone,
    ) -> None:
        """Reads where `find` says. The slow search follows, in its turn, while no normal reading is there."""
        rating, confidence = self._read_zone(track, cuts[way], zone)
        if rating is not None:
            track.heading, track.zone = way, zone
            track.votes.append((rating, confidence))
        else:
            answered = track.doubt not in FINAL and self._ask(track, [cuts[way]])
            if track.doubt not in FINAL and not (answered and track.normal_ratings) and self._due():
                alone = track.votes.pop() if answered else None
                if self._search(track, image, body, angle, cuts, track.doubt):
                    if alone and alone[0] != track.votes[-1][0]:
                        track.votes[-1] = (None, 0.0)
                        track.doubt, track.zone = DISAGREE, None
                        track.normal_ratings.clear()
                else:
                    track.votes.append(alone if alone and track.doubt not in FINAL else (None, 0.0))
            elif not answered:
                track.votes.append((None, 0.0))
        if track.votes[-1][0] is not None and not track.detailed:  # after the rating, so it never delays it
            track.detailed, track.details = True, parse_capacitor(self._finder.read(cuts[way]))

    def _read_above_mark(self, track: _Track, cut: np.ndarray, way: float, lines: List[TextLine]) -> bool:
        track.doubt = ""
        mark = next((line for line in lines if MARK.search(line.text)), None)
        # Noise can make "5%" look like "15%". A clear MFD can still locate the same line.
        weak_mark = mark is not None and mark.confidence < self._cfg["min_confidence"]
        zone = _zone_at_unit(cut) if (track.body.dim or weak_mark) and len(lines) >= PRINT_LINES else None
        if zone is None:
            if mark is None or (weak_mark and track.evidence is not None):
                return False
            zone = _zone_above(mark, cut.shape)
        if track.evidence is not None:
            # A clear mark or unit establishes the heading even if the digits are blurred.
            track.details, track.detailed = parse_capacitor(lines), True
            self._read_upright(track, cut, way, zone)
            return True
        rating, confidence = self._read_zone(track, cut, zone)
        if rating is None:
            return False
        track.heading, track.zone, track.details, track.detailed = way, zone, parse_capacitor(lines), True
        track.votes.append((rating, confidence))
        return True

    def _read_zone(
        self, track: _Track, cut: np.ndarray, zone: Zone, prediction: Optional[str] = None, sure: float = 0.0
    ) -> Tuple[Optional[str], float]:
        height, width = cut.shape[:2]
        left, top, right, bottom = zone
        spot = cut[round(top * height) : round(bottom * height), round(left * width) : round(right * width)]
        track.doubt = "Print unclear"
        if spot.size == 0:
            return None, 0.0
        limit = self._cfg["min_confidence"]
        first = _parse(self._primary.read_line(spot))
        confident = first.rating is not None and first.confidence >= limit
        if confident and prediction is not None and sure >= 0.7 and prediction != first.rating:
            track.doubt = DISAGREE
            return None, 0.0
        read = first
        if not confident or any(r is not None and r != first.rating for r, _ in track.votes):
            read = _parse(self._backup.read_line(spot))
            track.used_backup = True
            confident = read.rating is not None and read.confidence >= limit
            if not confident or first.rating not in (None, read.rating):
                if first.decimal_unclear:
                    track.doubt = "Decimal point unclear"
                elif first.rating is not None and read.rating is not None:
                    track.doubt = DISAGREE
                return None, 0.0
            if prediction is not None and sure >= 0.7 and prediction != read.rating:
                track.doubt = DISAGREE
                return None, 0.0
        # Agreement saves the slower ink comparison, which often fails on motion blur.
        if (prediction == read.rating and sure >= 0.5) or _ink_fits(cut, zone, read.rating):
            track.normal_ratings.add(read.rating)
            if track.evidence is not None and not track.detailed and not track.details.voltage:
                track.details = read  # only what the line itself gives us, no full-body search
            return read.rating, read.confidence
        track.doubt = DAMAGED
        return None, 0.0

    # Vote

    def _decide(self, track: _Track) -> None:
        ratings = Counter(rating for rating, _ in track.votes if rating is not None)
        rating, votes = ratings.most_common(1)[0] if ratings else (None, 0)
        needed = self._cfg["agree"]
        limit = self._cfg["frames"]
        evidence = track.evidence
        answer, certainty = evidence.answer() if evidence is not None else (None, 0.0)
        if evidence is not None and answer is not None and certainty >= 0.9:
            # Only consecutive unreadable pictures warrant another heading check.
            track.check_heading_at = evidence.pictures + RECHECK_EVERY
        accumulating = evidence is not None and evidence.pictures > 0
        if answer is not None and answer not in self._ratings and not ratings and track.doubt != DISAGREE:
            track.doubt = UNKNOWN
        reason = "Frames disagree" if len(ratings) > 1 else track.doubt
        enough_share = True
        if (self._give_up is not None or accumulating) and not track.body.touching:
            # The usual five frames cannot cover even the shortest evidence decision.
            limit = self._give_up if self._give_up is not None else max(limit, AFTER_DISAGREE)
            if track.votes[-1][0] is None:
                if track.doubt == DISAGREE or (evidence is None and track.doubt == DAMAGED):
                    track.contradiction = True
                if track.last_doubt in ("", "Print not visible") or track.doubt not in ("Print not visible", "Print unclear"):
                    track.last_doubt = track.doubt
            elif len(ratings) > 1:
                track.last_doubt = "Frames disagree"
            reason = track.last_doubt or "Not enough votes"
            enough_share = votes >= 0.80 * sum(ratings.values())
        helper_only = evidence is None and self._rating_net is not None and rating not in track.normal_ratings
        if track.contradiction or helper_only:
            needed *= 2
        known = rating in self._ratings
        veto = known and answer is not None and answer != rating and certainty >= 0.99
        if votes >= needed and enough_share and not veto:
            self._one = track.body.area
            self._finish(track, Status.GREEN if known else Status.RED, rating, "Rating read" if known else "Unknown rating")
            return
        if evidence is not None:
            confirmed = bool(track.normal_ratings)
            pictures, threshold = (6, 0.995) if confirmed else (10, 0.9999)
            if track.contradiction:
                pictures, threshold = AFTER_DISAGREE, 0.9999
            if evidence.pictures >= pictures:
                if confirmed:
                    answer, certainty = evidence.answer(confirmed=True)
                supported = not confirmed or answer in track.normal_ratings
                if supported and answer in self._ratings and certainty >= threshold:
                    self._one = track.body.area
                    self._finish(track, Status.GREEN, answer, "Rating read", certainty)
                    return
        if veto:
            reason = track.last_doubt = "Frames disagree"
        if len(track.votes) >= limit:
            self._finish(track, Status.AMBER, None, reason)

    def _finish(
        self, track: _Track, status: Status, rating: Optional[str], reason: str, certainty: Optional[float] = None
    ) -> None:
        if status is Status.GREEN and not track.details.voltage and track.last_cut is not None:
            extra = parse_capacitor(self._finder.read(track.last_cut))
            track.details = replace(
                track.details,
                voltage=extra.voltage,
                tolerance=extra.tolerance or track.details.tolerance,
                date=extra.date or track.details.date,
            )
        track.last_cut = None
        ratings = Counter(r for r, _ in track.votes if r is not None)
        x, y, w, h = cv2.boundingRect(track.body.corners.astype(np.float32))
        track.result = CapacitorRead(
            track_id=track.id,
            status=status,
            rating=rating,
            confidence=certainty if certainty is not None else min(
                (c for r, c in track.votes if r == rating and r is not None), default=0.0
            ),
            votes=track.evidence.pictures if certainty is not None else max(ratings.values(), default=0),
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


def _zone_at_unit(cut: np.ndarray) -> Optional[Zone]:
    """Locate only the unit, never the digits. The usual readers and ink check still have to agree."""
    scale = SHAPE_SCALES[1]
    gray = cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    if h < SHAPE_ROWS or w < SHAPE_COLS * 2:
        return None
    match = cv2.matchTemplate(small.astype(np.float32), -_SHAPES[-1], cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(match)
    if score < 0.82 or x < SHAPE_COLS:
        return None
    margin = 6
    return (
        max(0, x - SHAPE_COLS - margin) / w,
        max(0, y - margin) / h,
        min(w, x + SHAPE_COLS + margin) / w,
        min(h, y + SHAPE_ROWS + margin) / h,
    )


def _ink_fits(cut: np.ndarray, zone: Zone, rating: str) -> bool:
    """Compares the printed digits with the known shapes. Glare and wires remove ink or add some."""
    height, width = cut.shape[:2]
    left, top, right, bottom = zone
    bottom = min(1.0, bottom + (bottom - top) / 6)  # the zone may cut the feet of the digits
    spot = cut[round(top * height) : round(bottom * height), round(left * width) : round(right * width)]
    line = _line_up(spot)
    if line is None:
        return False
    differences = [_difference(line, shape) for shape in _SHAPES[:-1]]
    if rating in SHAPE_RATINGS:
        worst = [max(difference) for difference in differences]
        mine = worst[SHAPE_RATINGS.index(rating)]
        return mine <= MAX_DIFFERENCE and mine == min(worst)
    if any(extra <= MAX_DIFFERENCE for _, extra in differences):
        return False  # one of ours with ink missing
    shape = _put_together(rating)
    return shape is not None and max(_difference(line, shape)) <= MAX_DIFFERENCE


def _put_together(rating: str) -> Optional[np.ndarray]:
    """The shape of a rating we do not make, from the digits of ours. None if we have no shape for a digit in its place."""
    parts = []
    for place, (start, end) in {0: (0, 19), 2: (19, 37), 3: (37, SHAPE_COLS)}.items():
        same = [shape[:, start:end] for known, shape in zip(SHAPE_RATINGS, _SHAPES) if known[place] == rating[place]]
        if len(rating) != 4 or not same:
            return None
        parts.append(same[0])
    return np.hstack(parts)


def _line_up(spot: np.ndarray) -> Optional[np.ndarray]:
    """The ink of the rating line in the size and position of the shapes, found by its "MFD"."""
    gray = cv2.cvtColor(spot, cv2.COLOR_BGR2GRAY).astype(np.float32)
    size = max(9, spot.shape[0] * 3 // 7 | 1)
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)), (0, 0), size / 4)
    ink = cv2.GaussianBlur(np.maximum(paper - gray, 0), (0, 0), 0.8)
    unit, border = _SHAPES[-1], 6
    found = (0.0, 0.0, 0.0, 0.0)
    for scale in SHAPE_SCALES:
        small = cv2.resize(ink, None, fx=1 / scale, fy=1 / scale, interpolation=cv2.INTER_AREA)
        small = cv2.copyMakeBorder(small, border, border, border, border, cv2.BORDER_REPLICATE)
        if small.shape[0] < SHAPE_ROWS or small.shape[1] < SHAPE_COLS:
            return None
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(small, unit, cv2.TM_CCOEFF_NORMED))
        found = max(found, (score, scale, (x - border) * scale, (y - border) * scale))
    _, scale, x, y = found
    if not scale:
        return None
    place = np.array([[scale, 0, x], [0, scale, y]], np.float32)
    try:
        _, place = cv2.findTransformECC(unit, ink, place, cv2.MOTION_AFFINE, (3, 50, 1e-4))
    except cv2.error:  # no "MFD" to line up with
        return None
    place = place.copy()
    place[:, 2] -= place[:, 0] * SHAPE_COLS
    return cv2.warpAffine(ink, place, (2 * SHAPE_COLS, SHAPE_ROWS), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _difference(line: np.ndarray, digits: np.ndarray) -> Tuple[float, float]:
    """Most ink missing and most ink too much in any 3 x 3 spot of the digits. Even light and blur are taken out first."""
    y, x = np.mgrid[-1 : 1 : SHAPE_ROWS * 1j, -1 : 1 : 2 * SHAPE_COLS * 1j].astype(np.float32)
    shape = np.hstack([digits, _SHAPES[-1]])
    best = (math.inf, math.inf, math.inf)
    for blur in (0, 0.8, 1.3, 1.8):
        soft = cv2.GaussianBlur(shape, (0, 0), blur) if blur else shape
        parts = np.stack([soft, soft * x, soft * y, np.ones_like(soft)], axis=-1).reshape(-1, 4)
        ink, across, down, rest = np.linalg.lstsq(parts, line.reshape(-1), rcond=None)[0]
        strength = np.maximum(ink + across * x + down * y, 0.05 * max(ink, 1e-3))
        gap = (((line - rest) / strength - soft) / soft.max())[2:24, 2:SHAPE_COLS]
        spots = cv2.blur(gap, (3, 3))
        best = min(best, (float((gap**2).mean()), float(-spots.min()), float(spots.max())))
    return best[1], best[2]
