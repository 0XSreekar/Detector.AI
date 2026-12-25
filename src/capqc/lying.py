"""Conservative side-view capacitor detection using standing tops for scale."""

import cv2
import numpy as np


def _has_print_and_leads(small, center, width, length, angle):
    # Orient the body vertically and normalize it to 36 x 72, with both ends visible.
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0] *= 36 / width
    matrix[1] *= 72 / length
    matrix[:, 2] = (36, 60) - matrix[:, :2] @ center
    patch = cv2.warpAffine(small, matrix, (72, 120))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    level = gray[32:88, 24:48].mean()
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    if np.mean(ink[32:88, 24:48] > 0.08 * level) < 0.05:
        return False

    # Two separated narrow highlights must persist across most rows at one end.
    leads = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 7), np.uint8))
    for end in (leads[5:19, 10:62], leads[101:115, 10:62]):
        bright = end > 0.14 * level
        span = 51 - bright.argmax(axis=1) - bright[:, ::-1].argmax(axis=1)
        if np.count_nonzero(bright.any(axis=1) & (span >= 7) & (span <= 36)) >= 9:
            return True
    return False


def find_lying(image, tops):
    """Return (cx, cy, length, width, clockwise degrees from x) in input pixels."""
    if len(tops) == 0:
        return []
    scale = min(1.0, 960 / max(image.shape[:2]))
    diameter = 2 * scale * np.median([r for _, _, r in tops])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # White plastic stays neutral or cool in shade, unlike the warm cardboard.
    blue, _, red = cv2.split(small)
    mask = cv2.inRange(small, (65, 65, 65), (255, 255, 255))
    mask &= cv2.compare(blue, cv2.subtract(red, 6), cv2.CMP_GE)
    size = 2 * max(1, round(diameter / 10)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    found = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        center, (w, h), angle = cv2.minAreaRect(contour)
        if w > h:
            w, h, angle = h, w, angle + 90
        if not (0.75 * diameter <= w <= 1.35 * diameter and 1.6 * w <= h <= 2.4 * w):
            continue
        if cv2.contourArea(contour) < 0.80 * w * h:
            continue
        # A leaning unit's projected body meets its own circular top.
        box = cv2.boxPoints((center, (w, h), angle)) / scale
        if any(cv2.pointPolygonTest(box, (float(x), float(y)), True) >= -1.10 * r
               for x, y, r in tops):
            continue
        if _has_print_and_leads(small, center, w, h, angle):
            x, y = center
            found.append((x / scale, y / scale, h / scale, w / scale, (angle + 90) % 180))
    return found
