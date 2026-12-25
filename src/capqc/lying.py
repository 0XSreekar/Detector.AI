"""Conservative side-view capacitor detection using standing tops for scale."""

import cv2
import numpy as np


def _has_print_or_lead(small, center, width, length, angle):
    # Orient the body vertically and normalize it to 36 x 72, with both ends visible.
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0] *= 36 / width
    matrix[1] *= 72 / length
    matrix[:, 2] = (36, 60) - matrix[:, :2] @ center
    patch = cv2.warpAffine(small, matrix, (72, 120))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    level = gray[32:88, 24:48].mean()

    # Flat labels and box flaps can have print or wires crossing them. A cylinder
    # shades off toward both sides. Use the upper quartile to suppress dark ink.
    profile = np.percentile(gray[32:88], 75, axis=0)
    if max(profile[20:23].mean(), profile[50:53].mean()) > 0.95 * profile[30:43].mean():
        return False

    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    if np.mean(ink[32:88, 24:48] > 0.08 * level) >= 0.05:
        return True

    # Trace a narrow white ridge outward from the middle of either end.
    # Touching leads can form a single connected ridge.
    leads = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 7), np.uint8))
    blue, _, red = cv2.split(patch)
    white = (gray > 0.68 * level) & (blue >= cv2.subtract(red, 6))
    bright = (white & (leads > 0.14 * level)).astype(np.uint8)
    for end in (bright[22:4:-1], bright[98:116]):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(end)
        for label in np.unique(labels[:3, 26:47]):
            if label and stats[label, cv2.CC_STAT_HEIGHT] >= 12:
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
        if _has_print_or_lead(small, center, w, h, angle):
            x, y = center
            found.append((x / scale, y / scale, h / scale, w / scale, (angle + 90) % 180))
    return found
