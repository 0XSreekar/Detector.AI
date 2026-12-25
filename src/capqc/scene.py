"""Decides what is in view: nothing, a capacitor, an open box or a closed box."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from capqc.contracts import Scene

# Cardboard inside the box, measured on samples/box_open_5.jpg and box_full_50.jpg.
_BROWN_LOW, _BROWN_HIGH = (5, 50, 70), (25, 170, 255)
_BROWN_SHARE_OPEN = 0.20  # full open box 0.45, sticker side of the box 0.10
_CAPACITOR_MIN_AREA = 0.002
# The side with the sticker is small, but it has purple and red print: 2.5% and more of it, a capacitor 0.2% at most.
_SIDE_MIN_AREA, _PRINT_SHARE = 0.03, 0.01
_PRINT_LOW, _PRINT_HIGH = (120, 45, 30), (179, 255, 255)
_MAX_GAIN = 2.0
_ITEM_CONTRAST = 2.2  # brightest to darkest part: 2.7 and more in our photos, up to 1.6 on an empty surface
_EDGE_SHARE = 0.02  # share of the picture border a closed box may touch


def _has_box_print(region: np.ndarray, hsv: np.ndarray) -> bool:
    face = np.zeros(region.shape, np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(cv2.findNonZero(region.astype(np.uint8))), 1)
    return cv2.inRange(hsv, _PRINT_LOW, _PRINT_HIGH)[face > 0].mean() / 255 >= _PRINT_SHARE


class SceneDetector:
    """`update` returns the settled scene. `seen` is what the last frame alone shows, None if half in view."""

    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg["scene"]
        cap = cfg["capacitor"]
        self._white = ((0, 0, cap["white_min_value"]), (179, cap["white_max_saturation"], 255))
        self.reset()

    def reset(self) -> None:
        self._scene = Scene.EMPTY
        self._candidate: Optional[Scene] = None
        self._streak = 0
        self.seen: Optional[Scene] = Scene.EMPTY

    def update(self, image: np.ndarray) -> Scene:
        seen = self.seen = self.look(image)
        if seen is None or seen == self._scene:
            self._candidate, self._streak = None, 0
            return self._scene
        self._streak = self._streak + 1 if seen == self._candidate else 1
        self._candidate = seen
        if self._streak >= self._cfg["settle_frames"]:
            self._scene, self._candidate, self._streak = seen, None, 0
        return self._scene

    def look(self, image: np.ndarray) -> Optional[Scene]:
        """One frame on its own. None: something large is only partly in view."""
        scale = self._cfg["work_width"] / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # Dim light: with an item in view the brightest part is white. An empty surface has no such contrast.
        dark, bright = np.percentile(small.max(axis=2), (5, 99))
        gain = min(_MAX_GAIN, max(1.0, 235 / max(1.0, bright))) if bright > _ITEM_CONTRAST * dark else 1.0
        hsv = cv2.cvtColor(cv2.convertScaleAbs(small, alpha=gain), cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, *self._white)
        brown = cv2.inRange(hsv, _BROWN_LOW, _BROWN_HIGH)
        body = cv2.morphologyEx(white | brown, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        # 21 pixels removes wires but keeps a capacitor body
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(body)
        if count < 2:
            return Scene.EMPTY
        items = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        while items:
            area = stats[items[0], cv2.CC_STAT_AREA] / body.size
            region = labels == items[0]
            border = np.concatenate([region[0], region[-1], region[:, 0], region[:, -1]])
            cut_off = border.mean() > _EDGE_SHARE
            n_brown, n_white = np.count_nonzero(brown[region]), np.count_nonzero(white[region])
            opened = n_brown / max(1, n_brown + n_white) >= _BROWN_SHARE_OPEN
            if opened or not cut_off or area < self._cfg["box_min_area"] / 2 or _has_box_print(region, hsv):
                break
            items.pop(0)  # a white floor or wall beside the belt, or a box of which no print is in view yet
        if not items:
            return Scene.EMPTY
        if area >= self._cfg["box_min_area"] or not opened and area >= _SIDE_MIN_AREA and _has_box_print(region, hsv):
            return Scene.OPEN_BOX if opened else None if cut_off else Scene.CLOSED_BOX
        if area >= self._cfg["box_min_area"] / 2 and cut_off:
            return None  # a box moving in or out, or an arm
        # a capacitor is white; a brown blob alone is not one
        whites = [np.count_nonzero(white[labels == i]) / body.size for i in items]
        return Scene.CAPACITOR if max(whites) >= _CAPACITOR_MIN_AREA else Scene.EMPTY
