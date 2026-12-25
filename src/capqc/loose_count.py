"""Counts the capacitors of a box that is far from full: standing ones by their tops, and lying ones. For looking only."""
from __future__ import annotations

from collections import Counter, deque
from typing import Callable, List, Optional, Tuple

import numpy as np

from capqc.contracts import Overlay, Status

_FRAMES, _AGREE = 5, 4


class LooseCounter:
    def __init__(self, find_tops: Callable, find_lying: Callable) -> None:
        self._find_tops, self._find_lying = find_tops, find_lying
        self.reset()

    def reset(self) -> None:
        self._votes: deque = deque(maxlen=_FRAMES)
        self._marks: List[Overlay] = []

    def update(self, image: np.ndarray) -> Optional[Tuple[int, int]]:
        """(standing, lying) when 4 of the last 5 pictures agree, else None."""
        tops = self._find_tops(image)
        lying = self._find_lying(image, tops)
        self._votes.append((len(tops), len(lying)))
        self._marks = [Overlay("circle", ((round(x), round(y)),), Status.NONE, "", round(r)) for x, y, r in tops]
        self._marks += [Overlay("polygon", _corners(*body), Status.NONE) for body in lying]
        found, votes = Counter(self._votes).most_common(1)[0]
        return found if votes >= _AGREE else None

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
