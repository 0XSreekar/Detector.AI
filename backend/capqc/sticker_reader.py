"""Reads the rating and the quantity on the sticker of the closed box."""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import List, Optional

import cv2
import numpy as np

from capqc.contracts import Frame, LabelRead, Overlay, ParsedSticker, Status, TextLine, TextReader
from capqc.rating_parser import parse_sticker

# RapidOCR turns tall lines itself, so reading upright and upside down covers all four directions.
UPRIGHT, UPSIDE_DOWN = 0, 2  # quarter turns
TWO_STICKERS = "Two different stickers"
IMPORTANT = re.compile(r"MFD|[uµμ]F\b|QTY|\bNO\W?S\b|PCS", re.IGNORECASE)


class StickerReader:
    """Call only while a closed box is in view. The result is returned once, then `reset` starts a new box."""

    def __init__(self, cfg: dict, primary: TextReader, backup: Optional[TextReader] = None) -> None:
        self._cfg = cfg["sticker"]
        self._give_up = self._cfg.get("give_up_frames")
        self._primary = primary
        self._backup = backup
        self._turns = [UPRIGHT, UPSIDE_DOWN]
        self.reset()

    def reset(self) -> None:
        self._reads: List[ParsedSticker] = []
        self._seen = 0
        self._last_text = ""
        self._doubt = ""
        self._conflict_frames = 0
        self._rechecks = 0
        self._sideways: Optional[bool] = None
        self._empty = 0  # frames in a row without a rating or a quantity
        self._used_backup = False
        self._result: Optional[LabelRead] = None
        self._outlines: List[np.ndarray] = []
        self._track: Optional[_Track] = None

    def update(self, frame: Frame) -> Optional[LabelRead]:
        if self._result is not None:
            return None
        self._seen += 1
        if self._conflict_frames >= 2:
            # No more OCR can change the verdict. Keep the usual reporting deadline.
            self._outlines = []
            if self._give_up is None or self._seen >= self._give_up:
                self._result = self._final()
            return self._result
        image = frame.image
        # Keep the print direction while it works. Recheck after a miss or a change of box.
        sideways = self._sideways if self._sideways is not None else _sideways(image)
        if sideways:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        read = self._read(image)
        self._sideways = sideways if _found(read) == 2 else None
        if sideways:
            self._outlines = [np.column_stack((image.shape[0] - p[:, 1], p[:, 0])) for p in self._outlines]
        self._last_text = read.raw_text
        if read.rating_value is None and read.quantity is None:
            self._empty += 1
        else:
            self._empty = 0
            self._reads.append(read)
        self._result = self._decide(read, image)
        return self._result

    def finish(self) -> Optional[LabelRead]:
        """Ignore a glimpse unless two pictures already confirmed different stickers."""
        if self._result is not None or (self._seen < self._cfg["frames"] and self._conflict_frames < 2):
            return None
        self._result = self._final()
        return self._result

    def overlays(self) -> List[Overlay]:
        status = self._result.status if self._result else Status.NONE
        return [Overlay("polygon", tuple((int(x), int(y)) for x, y in outline), status) for outline in self._outlines]

    def _read(self, image: np.ndarray) -> ParsedSticker:
        """The rating and the quantity must come from one direction. Text read upside down can look like a rating."""
        best, self._outlines = ParsedSticker(), []
        picture = []
        for turns in list(self._turns):
            turned = _turn(image, turns)
            # The last successful direction is first. A miss spends no vote and
            # discards the old position even if the full search also fails.
            if self._track is not None and self._seen - self._track.frame < 4:
                confirmed = self._confirm(self._track, turned)
                if confirmed is not None:
                    self._outlines = _outlines(confirmed, turned, turns)
                    return parse_sticker(confirmed)
            self._track = None
            lines = [sure for line in self._primary.read(turned) if (sure := self._sure(line, turned))]
            read = parse_sticker(lines)
            parsed = [parse_sticker([line]) for line in lines]
            # Combine directions only to veto a picture, never to assemble a vote.
            picture.extend(parsed)
            if _two_stickers(picture):
                self._note_conflict()
                return ParsedSticker(raw_text=read.raw_text)
            if self._give_up is not None and _conflict(parsed):
                self._doubt = TWO_STICKERS
                return ParsedSticker(raw_text=read.raw_text)
            fields = [line for line, part in zip(lines, parsed) if _found(part)]
            if _found(read) > _found(best) or not best.raw_text:
                best = read
                self._outlines = _outlines(fields, turned, turns)
            if _found(read) == 2:
                self._turns.sort(key=lambda t: t != turns)  # try this direction first next time
                if _two_decimals(read.rating_value):
                    if self._suspect(lines, turned, read.rating_value):
                        self._doubt = self._doubt or "Rating not clear"
                        return ParsedSticker(raw_text=read.raw_text)
                    # Keep searching the whole view on duplicated or combined fields.
                    if not self._conflict_frames and len(fields) == 2 and all(_found(part) <= 1 for part in parsed):
                        self._track = _Track(turned, fields, self._seen)
                break
        return best

    def _confirm(self, track: _Track, image: np.ndarray) -> Optional[List[TextLine]]:
        shift = track.shift(image)
        if shift is None:
            return None
        lines = []
        for polygon, expected in track.fields:
            moved = polygon + shift
            line = self._primary.read_line(_straighten(image, moved, margin=True))
            if not line:
                return None
            sure = self._sure(TextLine(line.text, line.confidence, moved), image)
            # A backup can confirm a weak line, but cannot fill in a missing digit here.
            if not sure or _field_value(line) != expected or _field_value(sure) != expected:
                return None
            lines.append(sure)
        if self._suspect(lines, image, parse_sticker(lines).rating_value):
            self._doubt = self._doubt or "Rating not clear"
            return None
        return lines

    def _suspect(self, lines: List[TextLine], image: np.ndarray, rating: Decimal) -> bool:
        """A second cut can veto a vote, never supply one. A glare stripe can fool both cuts."""
        for line in lines:
            if parse_sticker([line]).rating_value != rating:
                continue
            flat = _straighten(image, line.polygon)
            if _bright_bar(flat):
                return True
            pad = max(1, flat.shape[0] // 12)
            again = self._primary.read_line(cv2.copyMakeBorder(flat, pad, pad, pad, pad, cv2.BORDER_REPLICATE))
            if again and again.confidence >= self._cfg["min_confidence"]:
                other = parse_sticker([again]).rating_value
                if other is not None and other != rating:
                    return True
        return False

    def _sure(self, line: TextLine, image: np.ndarray) -> Optional[TextLine]:
        """The line itself, the backup reader's version of it when it is doubtful, or None when it stays doubtful."""
        limit = self._cfg["min_confidence"]
        read = parse_sticker([line])
        if not IMPORTANT.search(line.text) or (_found(read) and line.confidence >= limit):
            return line
        flat = _straighten(image, line.polygon)
        if "MFD" in line.text.upper() and _bright_bar(flat):
            self._doubt = self._doubt or "Rating not clear"
            return None
        if self._backup is None:
            return None
        second = self._backup.read_line(flat)
        self._used_backup = True
        if second is None or second.confidence < limit:
            return None
        again = parse_sticker([second])
        same = (read.rating_value, read.quantity) == (again.rating_value, again.quantity)
        if self._give_up is not None and _conflict([read, again]):
            # A weak upside-down "2.0 MFD" is neither a vote nor evidence against a full rating.
            if read.quantity is None and read.rating_value is not None and not _two_decimals(read.rating_value):
                return None
            self._doubt = self._doubt or "Frames disagree"
        return TextLine(second.text, second.confidence, line.polygon) if same or not _found(read) else None

    def _note_conflict(self) -> None:
        # One picture may be a misread. A second, even after a gap, rules out GREEN until reset.
        self._conflict_frames += 1
        self._doubt = TWO_STICKERS
        self._track = None
        if self._give_up is None:
            # Give a single misread a fresh short window, even on the deciding picture.
            self._reads.clear()
            self._empty = 0

    def _other_sticker(self, image: np.ndarray, last: ParsedSticker) -> bool:
        """Looks once in the direction that was not needed so far for another rating or quantity."""
        turned = _turn(image, self._turns[-1])
        reads = [parse_sticker([sure]) for line in self._primary.read(turned) if (sure := self._sure(line, turned))]
        if _two_stickers([last, *reads]):
            self._note_conflict()
            return True
        # Our own sticker read upside down can look like "2.0", so only a full rating counts.
        ratings = {r.rating_value for r in reads if r.rating_value is not None and _two_decimals(r.rating_value)}
        quantities = {r.quantity for r in reads if r.quantity is not None}
        return bool(ratings - {last.rating_value} or quantities - {last.quantity})

    def _decide(self, last: ParsedSticker, image: np.ndarray) -> Optional[LabelRead]:
        patient = self._give_up is not None
        full = [r for r in self._reads if _found(r) == 2]
        # Decimal("2.5") equals Decimal("2.50"). A missing digit must never add a patient vote.
        eligible = [r for r in full if _two_decimals(r.rating_value)] if patient else full
        counts = Counter((r.rating_value, r.quantity) for r in eligible)
        if patient and _conflict(self._reads):
            self._doubt = self._doubt or "Frames disagree"
        pair, votes = counts.most_common(1)[0] if counts else (None, 0)
        needed = self._cfg["agree"] * (2 if patient and self._doubt else 1)
        complete = _found(last) == 2 and _two_decimals(last.rating_value)
        clear = complete and (last.rating_value, last.quantity) == pair and 5 * votes >= 4 * len(full)
        ready = votes >= needed and (not patient or clear)
        # While a conflict is open, check the reverse even before the vote threshold.
        # A forward conflict returned an empty read, so it cannot count twice.
        if (ready and complete) or (self._conflict_frames == 1 and _found(last) == 2):
            if self._other_sticker(image, last):
                self._doubt = TWO_STICKERS
                ready = clear = False
        if self._conflict_frames:
            self._rechecks = self._rechecks + 1 if clear else 0
            ready = ready and self._conflict_frames == 1 and self._rechecks >= self._cfg["agree"]
        if ready:
            agreed = [r for r in eligible if (r.rating_value, r.quantity) == pair]
            sure, text = min(r.confidence for r in agreed), agreed[-1].raw_text
            if not _two_decimals(pair[0]):
                return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Rating not clear", self._used_backup)
            # The reverse view can itself uncover a disagreement with the backup.
            if not patient or not self._doubt or votes >= 2 * self._cfg["agree"]:
                return LabelRead(Status.GREEN, True, *pair, text, sure, "Sticker read", self._used_backup)
        if patient:
            return self._final() if self._seen >= self._give_up else None
        if self._conflict_frames != 1 and self._doubt == TWO_STICKERS:
            return self._final()
        if len(self._reads) < self._cfg["frames"] and self._empty < self._cfg["no_sticker_frames"]:
            return None
        return self._final()

    def _final(self) -> LabelRead:
        text = self._reads[-1].raw_text if self._reads else self._last_text
        if self._doubt:
            return LabelRead(Status.AMBER, True, None, None, text, 0.0, self._doubt, self._used_backup)
        if not self._reads:
            return LabelRead(Status.RED, False, None, None, text, 0.0, "No sticker", self._used_backup)
        full = Counter((r.rating_value, r.quantity) for r in self._reads if _found(r) == 2)
        if any(not _two_decimals(r[0]) and n >= self._cfg["agree"] for r, n in full.items()):
            return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Rating not clear", self._used_backup)
        if len(full) > 1 or max(full.values(), default=0) * 2 > len(self._reads):
            return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Frames disagree", self._used_backup)
        return LabelRead(Status.RED, True, None, None, text, 0.0, "Unreadable sticker", self._used_backup)


def _turn(image: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(image) if turns == UPRIGHT else cv2.rotate(image, cv2.ROTATE_180)


def _outlines(lines: List[TextLine], image: np.ndarray, turns: int) -> List[np.ndarray]:
    return [line.polygon if turns == UPRIGHT else np.array(image.shape[1::-1]) - line.polygon for line in lines]


def _field_value(line: TextLine) -> tuple:
    read = parse_sticker([line])
    # Compare the printed precision too. Decimal equality alone accepts 2.5 for 2.50.
    return str(read.rating_value), read.quantity


class _Track:
    """Match against the last full scan, never against an accumulated estimate of motion."""

    def __init__(self, image: np.ndarray, fields: List[TextLine], frame: int) -> None:
        self.frame = frame
        self.fields = [(line.polygon.copy(), _field_value(line)) for line in fields]
        self.shape = image.shape
        self.step = max(1, round(max(image.shape[:2]) / 960))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = self._small(gray)
        self.ink = cv2.dilate(_ink(small), np.ones((5, 5), np.uint8))
        # Align the patch with the thumbnail grid so the coarse shift scales directly.
        points = np.vstack([line.polygon for line in fields]) / self.step
        self.x, self.y = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 2)
        right, bottom = np.ceil(points.max(axis=0)).astype(int) + 2
        self.coarse = small[self.y:bottom, self.x:right].copy()
        self.patch = gray[self.y * self.step:bottom * self.step, self.x * self.step:right * self.step].copy()

    def _small(self, gray: np.ndarray) -> np.ndarray:
        if self.step == 1:
            return gray
        return cv2.resize(gray, None, fx=1 / self.step, fy=1 / self.step, interpolation=cv2.INTER_AREA)

    def shift(self, image: np.ndarray) -> Optional[np.ndarray]:
        if image.shape != self.shape or self.coarse.size == 0 or self.coarse.std() < 5:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = self._small(gray)
        score, (x, y) = _match(small, self.coarse)
        if score < 0.80:
            return None
        # A good match alone says nothing about a second sticker entering
        # elsewhere. Search again if a patch of new print appeared anywhere.
        dx, dy = x - self.x, y - self.y
        old = cv2.warpAffine(self.ink, np.float32([[1, 0, dx], [0, 1, dy]]), small.shape[::-1])
        new = ((_ink(small) > 65) & (old < 40)).astype(np.uint8)
        if cv2.boxFilter(new, cv2.CV_16U, (16, 16), normalize=False).max() >= 24:
            return None
        h, w = self.patch.shape
        left, top = max(0, (x - 2) * self.step), max(0, (y - 2) * self.step)
        window = gray[top:(y + 2) * self.step + h, left:(x + 2) * self.step + w]
        if window.shape[0] < h or window.shape[1] < w:
            return None
        score, (u, v) = _match(window, self.patch)
        if score < 0.92:
            return None
        return np.float32([left + u - self.x * self.step, top + v - self.y * self.step])


def _match(gray: np.ndarray, patch: np.ndarray) -> tuple:
    _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED))
    return score, location


def _ink(gray: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))


def _two_stickers(reads: List[ParsedSticker]) -> bool:
    """Two different full ratings suffice. Otherwise require both fields twice in this picture."""
    ratings = [r.rating_value for r in reads if r.rating_value is not None]
    if len(ratings) < 2:
        return False
    if len({rating for rating in ratings if _two_decimals(rating)}) > 1:
        return True
    quantities = [r.quantity for r in reads if r.quantity is not None]
    return len(quantities) >= 2 and (len(set(ratings)) > 1 or len(set(quantities)) > 1)


def _conflict(reads: List[ParsedSticker]) -> bool:
    return (
        len({r.rating_value for r in reads if r.rating_value is not None}) > 1
        or len({r.quantity for r in reads if r.quantity is not None}) > 1
    )


def _bright_bar(flat: np.ndarray) -> bool:
    """Look for a narrow highlight brighter than the paper across the number before MFD."""
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bright = (gray[:, : (w + 1) // 2] > np.percentile(gray, 75) + 16).astype(np.uint8)
    for _, _, width, height, area in cv2.connectedComponentsWithStats(bright)[2][1:]:
        if max(width, height) >= 0.4 * h and min(width, height) <= 0.35 * h and area >= h:
            return True
    return False


def _sideways(image: np.ndarray) -> bool:
    """RapidOCR can rotate a line only if it first detects it. Look for rows of dark print before 4K is reduced."""
    scale = 960 / max(image.shape[:2])
    if scale >= 0.5:
        return False
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = (_ink(gray) > 65).astype(np.uint8)

    def rows(dots):
        joined = cv2.dilate(dots, np.ones((1, 7), np.uint8))
        boxes = cv2.connectedComponentsWithStats(joined)[2][1:]
        return sum(1 for _, _, w, h, area in boxes if 4 <= h <= 24 and w >= 23 and w > 3 * h and area > 0.35 * w * h)

    return rows(mask.T) > max(3, rows(mask))


def _found(read: ParsedSticker) -> int:
    return (read.rating_value is not None) + (read.quantity is not None)


def _two_decimals(rating: Decimal) -> bool:
    """Our stickers print 2.50. A 2.5 has lost a digit."""
    return rating.as_tuple().exponent == -2


def _straighten(image: np.ndarray, polygon: np.ndarray, margin: bool = False) -> np.ndarray:
    corners = polygon.astype(np.float32)
    width = max(1, round(float(np.linalg.norm(corners[1] - corners[0]))))
    height = max(1, round(float(np.linalg.norm(corners[3] - corners[0]))))
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    pad = max(1, min(width, height) // 24) if margin else 0
    matrix = cv2.getPerspectiveTransform(corners, target + pad)
    flat = cv2.warpPerspective(image, matrix, (width + 2 * pad, height + 2 * pad))
    return np.ascontiguousarray(np.rot90(flat)) if height >= 1.5 * width else flat
