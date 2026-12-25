"""Counts the capacitors of a box that is far from full: standing ones by their tops, and lying ones. For looking only."""
from __future__ import annotations

from collections import Counter, deque
from typing import Callable, List, Optional, Tuple

import numpy as np

from capqc.contracts import Overlay, Status

_FRAMES, _AGREE = 9, 7


class LooseCounter:
    def __init__(self, find_tops: Callable, find_lying: Callable) -> None:
        self._find_tops, self._find_lying = find_tops, find_lying
        self.reset()

    def reset(self) -> None:
        self._votes: deque = deque(maxlen=_FRAMES)
        self._marks: List[Overlay] = []
        self._agreed: Optional[Tuple[int, int]] = None
        self._doubt = 0

    def update(self, image: np.ndarray) -> Optional[Tuple[int, int]]:
        """(standing, lying) that 7 of 9 pictures agreed on. It stays until others agree, or 9 pictures are in doubt."""
        tops = self._find_tops(image)
        lying = self._find_lying(image, tops)
        now = len(tops), len(lying)
        self._votes.append(now)
        found, votes = Counter(self._votes).most_common(1)[0]
        self._doubt = 0 if votes >= _AGREE else self._doubt + 1
        if votes >= _AGREE:
            self._agreed = found
        elif self._doubt >= _FRAMES:
            self._agreed = None
        if now == self._agreed or self._agreed is None:  # the marks always fit the number
            self._marks = [Overlay("circle", ((round(x), round(y)),), Status.NONE, "", round(r)) for x, y, r in tops]
            self._marks += [Overlay("polygon", _corners(*body), Status.NONE) for body in lying]
        return self._agreed

    def overlays(self) -> List[Overlay]:
        return self._marks


def _corners(x: float, y: float, length: float, width: float, angle: float) -> tuple:
    turn = np.radians(angle)
    along = np.array([np.cos(turn), np.sin(turn)]) * length / 2
    across = np.array([-np.sin(turn), np.cos(turn)]) * width / 2
    return tuple((round(x + dx), round(y + dy)) for dx, dy in
                 (along + across, along - across, -along - across, -along + across))


def words(found: Tuple[int, int]) -> str:
    standing, lying = found
    return f"{standing + lying} ({standing} standing, {lying} lying)" if lying else str(standing)
