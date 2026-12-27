"""The trained lid model, checked for shine and plain caps in a hole, and against the OpenCV counter."""
from __future__ import annotations

import math
from typing import List

import cv2
import numpy as np

from capqc.circle_lids import CircleLidDetector
from capqc.lid_counter import Detection, YoloLidDetector

_N = 40
_y, _x = np.mgrid[:_N, :_N]
_CORE = np.hypot(_x - (_N - 1) / 2, _y - (_N - 1) / 2) < .6 * _N / 2


class TrainedLids:
    def __init__(self, cfg: dict) -> None:
        lids, threads = cfg["lids"], cv2.getNumThreads()
        self._model = YoloLidDetector(lids["model"], lids["image_size"], lids["min_confidence"])
        self._circles = CircleLidDetector(cfg["box"]["rows"], cfg["box"]["cols"])
        self.names = self._model.names
        # The first look loads the model and takes seconds. Done here, or the first box passes before it is counted.
        # It needs something to find, because an empty picture skips half of the work.
        box = np.full((2160, 3840, 3), (75, 110, 145), np.uint8)
        for i in range(50):
            x, y = 1000 + 200 * (i % 10), 700 + 200 * (i // 10)
            cv2.circle(box, (x, y), 95, (225, 228, 230), -1)
            cv2.circle(box, (x, y), 12, (20, 20, 20), -1)
        self._model.detect(box)
        # Ultralytics sets OpenCV to one thread, which halves the speed of the whole app.
        cv2.setNumThreads(threads)

    def detect(self, image: np.ndarray) -> List[Detection]:
        found = self._model.detect(image)
        lids = [d for d in found if d[0] == "lid"]
        if not lids:
            return found
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        marks = [_mark(gray, *d[1:4]) for d in lids]
        # A real top has sockets or wires on it. The model learned that itself (26 Dec: 0 of 40 plain discs and shines
        # taken for a top), so this only stops a surface without any mark. A stricter limit dropped tops with blue wires.
        limit = max(.85, 2.2 * float(np.median(marks)))
        found = [d for d in found if d[0] != "lid"] + [d for d, mark in zip(lids, marks) if mark < limit]
        # Where one sees a top and the other a hole, neither counts. The place is then hidden, which is Amber.
        circles = self._circles.detect(image)
        return [d for d in found if not any(
            c[0] != d[0] and math.hypot(c[1] - d[1], c[2] - d[2]) < .5 * d[3] for c in circles)]

    def loose(self, image: np.ndarray) -> list:
        """(x, y, r) of each top that the model is sure of or both counters see, wherever it stands.
        The check for shine in a full box would drop a clean top with white wires, so it is not used here."""
        tops = [c for c in self._circles.detect(image) if c[0] == "lid"]
        return [d[1:4] for d in self._model.detect(image) if d[0] == "lid" and (d[4] >= .8 or any(
            math.hypot(c[1] - d[1], c[2] - d[2]) < .5 * d[3] for c in tops))]


def _mark(gray: np.ndarray, x: float, y: float, r: float) -> float:
    """Darkest point of the top divided by its mean: near 1 is a plain surface."""
    side = max(3, round(2 * r))
    top = cv2.resize(cv2.getRectSubPix(gray, (side, side), (x, y)), (_N, _N), interpolation=cv2.INTER_AREA)[_CORE]
    return float(top.min()) / max(1.0, float(top.mean()))
