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

    def __init__(self, cfg: dict, primary: TextReader, backup: TextReader) -> None:
        self._cfg = cfg["sticker"]
        self._primary = primary
        self._backup = backup
        self._turns = [UPRIGHT, UPSIDE_DOWN]
        self.reset()

    def reset(self) -> None:
        self._reads: List[ParsedSticker] = []
        self._empty = 0  # frames in a row without a rating or a quantity
        self._used_backup = False
        self._result: Optional[LabelRead] = None
        self._outlines: List[np.ndarray] = []

    def update(self, frame: Frame) -> Optional[LabelRead]:
        if self._result is not None:
            return None
        read = self._read(frame.image)
        if read.rating_value is None and read.quantity is None:
            self._empty += 1
        else:
            self._empty = 0
            self._reads.append(read)
        self._result = self._decide(read, frame.image)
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
            if _found(read) > _found(best) or not best.raw_text:
                best = read
                self._outlines = [
                    line.polygon if turns == UPRIGHT else np.array(image.shape[1::-1]) - line.polygon
                    for line in lines
                    if _found(parse_sticker([line]))
                ]
            if _found(read) == 2:
                self._turns.sort(key=lambda t: t != turns)  # try this direction first next time
                break
        return best

    def _sure(self, line: TextLine, image: np.ndarray) -> Optional[TextLine]:
        """The line itself, the backup reader's version of it when it is doubtful, or None when it stays doubtful."""
        limit = self._cfg["min_confidence"]
        read = parse_sticker([line])
        if not IMPORTANT.search(line.text) or (_found(read) and line.confidence >= limit):
            return line
        second = self._backup.read_line(_straighten(image, line.polygon))
        self._used_backup = True
        if second is None or second.confidence < limit:
            return None
        again = parse_sticker([second])
        same = (read.rating_value, read.quantity) == (again.rating_value, again.quantity)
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
        full = Counter((r.rating_value, r.quantity) for r in self._reads if _found(r) == 2)
        pair, votes = full.most_common(1)[0] if full else (None, 0)
        if votes >= self._cfg["agree"]:
            agreed = [r for r in self._reads if (r.rating_value, r.quantity) == pair]
            sure, text = min(r.confidence for r in agreed), agreed[-1].raw_text
            if not _two_decimals(pair[0]):
                return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Rating not clear", self._used_backup)
            if self._other_sticker(image, pair):
                return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Two different stickers", self._used_backup)
            return LabelRead(Status.GREEN, True, *pair, text, sure, "Sticker read", self._used_backup)
        if self._empty >= self._cfg["no_sticker_frames"] and not self._reads:
            return LabelRead(Status.RED, False, None, None, last.raw_text, 0.0, "No sticker", self._used_backup)
        if len(self._reads) < self._cfg["frames"] and self._empty < self._cfg["no_sticker_frames"]:
            return None
        text = self._reads[-1].raw_text
        if len(full) > 1 or votes * 2 > len(self._reads):
            return LabelRead(Status.AMBER, True, None, None, text, 0.0, "Frames disagree", self._used_backup)
        return LabelRead(Status.RED, True, None, None, text, 0.0, "Unreadable sticker", self._used_backup)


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
