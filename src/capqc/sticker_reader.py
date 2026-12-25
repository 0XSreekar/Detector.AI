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
        self._sideways: Optional[bool] = None
        self._empty = 0  # frames in a row without a rating or a quantity
        self._used_backup = False
        self._result: Optional[LabelRead] = None
        self._outlines: List[np.ndarray] = []

    def update(self, frame: Frame) -> Optional[LabelRead]:
        if self._result is not None:
            return None
        self._seen += 1
        image = frame.image
        # Keep the print direction while it works. Recheck after a miss or a change of box.
        sideways = self._sideways if self._sideways is not None else _sideways(image)
        if sideways:
            image = np.rot90(image)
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
        """The box is leaving. Never issue a second verdict or judge a glimpse."""
        if self._result is not None or self._seen < self._cfg["frames"]:
            return None
        self._result = self._final()
        return self._result

    def overlays(self) -> List[Overlay]:
        status = self._result.status if self._result else Status.NONE
        return [Overlay("polygon", tuple((int(x), int(y)) for x, y in outline), status) for outline in self._outlines]

    def _read(self, image: np.ndarray) -> ParsedSticker:
        """The rating and the quantity must come from one direction. Text read upside down can look like a rating."""
        best, self._outlines = ParsedSticker(), []
        for turns in list(self._turns):
            turned = np.ascontiguousarray(np.rot90(image, turns))
            lines = [sure for line in self._primary.read(turned) if (sure := self._sure(line, turned))]
            read = parse_sticker(lines)
            if self._give_up is not None and _conflict([parse_sticker([line]) for line in lines]):
                self._doubt = "Two different stickers"
                return ParsedSticker(raw_text=read.raw_text)
            if _found(read) > _found(best) or not best.raw_text:
                best = read
                self._outlines = [
                    line.polygon if turns == UPRIGHT else np.array(image.shape[1::-1]) - line.polygon
                    for line in lines
                    if _found(parse_sticker([line]))
                ]
            if _found(read) == 2:
                self._turns.sort(key=lambda t: t != turns)  # try this direction first next time
                if _two_decimals(read.rating_value) and self._suspect(lines, turned, read.rating_value):
                    self._doubt = self._doubt or "Rating not clear"
                    return ParsedSticker(raw_text=read.raw_text)
                break
        return best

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

    def _other_sticker(self, image: np.ndarray, pair: tuple) -> bool:
        """Looks once in the direction that was not needed so far for another rating or quantity."""
        turned = np.ascontiguousarray(np.rot90(image, self._turns[-1]))
        reads = [parse_sticker([sure]) for line in self._primary.read(turned) if (sure := self._sure(line, turned))]
        # Our own sticker read upside down can look like "2.0", so only a full rating counts.
        ratings = {r.rating_value for r in reads if r.rating_value is not None and _two_decimals(r.rating_value)}
        quantities = {r.quantity for r in reads if r.quantity is not None}
        return bool(ratings - {pair[0]} or quantities - {pair[1]})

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
        clear = (last.rating_value, last.quantity) == pair and 5 * votes >= 4 * len(full)
        if votes >= needed and (not patient or clear):
            agreed = [r for r in eligible if (r.rating_value, r.quantity) == pair]
            sure, text = min(r.confidence for r in agreed), agreed[-1].raw_text
            if not _two_decimals(pair[0]):
                return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Rating not clear", self._used_backup)
            if self._other_sticker(image, pair):
                self._doubt = "Two different stickers"
            elif not patient or not self._doubt or votes >= 2 * self._cfg["agree"]:
                # The reverse view can itself uncover a disagreement with the backup.
                return LabelRead(Status.GREEN, True, *pair, text, sure, "Sticker read", self._used_backup)
        if patient:
            return self._final() if self._seen >= self._give_up else None
        if self._doubt == "Two different stickers":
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
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    mask = (ink > 65).astype(np.uint8)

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


def _straighten(image: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    corners = polygon.astype(np.float32)
    width = max(1, round(float(np.linalg.norm(corners[1] - corners[0]))))
    height = max(1, round(float(np.linalg.norm(corners[3] - corners[0]))))
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    flat = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, target), (width, height))
    return np.ascontiguousarray(np.rot90(flat)) if height >= 1.5 * width else flat
