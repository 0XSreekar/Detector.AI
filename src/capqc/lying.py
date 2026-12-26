"""Conservative side-view detection for white cylindrical capacitors."""

import cv2
import numpy as np


def _white_limits(small, tops, scale):
    # Sample the interiors of known white tops. Use a sparse median so
    # crossing wires and the bright rims don't set the exposure.
    samples = []
    for x, y, r in tops:
        x, y = round(x * scale), round(y * scale)
        if 0 <= x < small.shape[1] and 0 <= y < small.shape[0]:
            d = max(1, round(r * scale / 2))
            step = max(1, d // 4)
            patch = small[max(0, y-d):y+d:step, max(0, x-d):x+d:step]
            samples.append(patch.reshape(-1, 3))
    # A single uncorroborated top can be a circular mark on a label.
    if len(samples) < 2:
        return 65, 6
    blue, green, red = np.median(np.concatenate(samples), axis=0)
    # Keep shaded print connected. Allow warm reflections from cardboard
    # on bodies and wires, reducing the allowance under blue lighting.
    floor = max(32, min(65, round(green / 3)))
    tint = max(6, round(.15 * red - max(0, blue - red)))
    return floor, tint


def _leads(patch, gray, level, need_pair, tint):
    # Leads can be white on cardboard or blue on a dark circular end.
    blue, _, red = cv2.split(patch)
    ridge = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((1, 9), np.uint8))
    white = (gray > .61 * level) & (blue >= cv2.subtract(red, max(8, tint))) & (ridge > .11 * level)
    colored = (blue > .28 * level) & (red < .57 * blue)
    for mask in (white, colored):
        for end in (mask[31:7:-1], mask[128:152]):
            # Only trace ridges starting near the middle of this end. Wires
            # can cross one another, so count distinct runs along the trace.
            _, labels, stats, _ = cv2.connectedComponentsWithStats(end.astype(np.uint8))
            traces = np.zeros_like(end)
            for label in set(labels[:10, 31:66].ravel()):
                if not label:
                    continue
                _, _, w, h, area = stats[label]
                if h >= 10 and w <= 34 and 1.2 * h <= area <= 9 * h:
                    traces |= labels == label
            if not need_pair and np.count_nonzero(traces.any(axis=1)) >= 15:
                return True
            starts = traces[:, 1:] & ~traces[:, :-1]
            if np.count_nonzero(starts.sum(axis=1) >= 2) >= 9:
                return True
    return False


def _is_body(image, scale, center, width, length, angle, need_pair, tint):
    # Sample original pixels so that narrow leads survive downsampling.
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0] *= 48 / width
    matrix[1] *= 96 / length
    # Account for the half-pixel offset in cv2.resize.
    matrix[:, 2] = (48, 80) - matrix[:, :2] @ (np.asarray(center) + .5 * (1 - scale))
    matrix[:, :2] *= scale
    patch = cv2.warpAffine(image, matrix, (96, 160))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

    # Allow the highlight to sit off axis, but require falloff inside
    # the cylinder, away from the silhouette and the round end caps.
    # The 80th percentile suppresses the darker printed characters.
    profile = np.partition(gray[52:108, 24:72], 44, axis=0)[44]
    level = profile[16:32].mean()
    left, right = profile[2:6].mean(), profile[-6:-2].mean()
    if max(left, right) > 1.01 * level or not 1.25 * level < left + right < 1.85 * level:
        return False
    if profile[6:11].mean() + profile[-11:-6].mean() > 1.97 * level:
        return False

    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8))
    marks = ink[48:112, 32:64] > .08 * level
    if marks.mean() >= .05 and np.count_nonzero(marks.sum(axis=1) >= 2) >= 24:
        return True
    return _leads(patch, gray, level, need_pair, tint)


def _contours(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def _split(contour, gray, minimum):
    # For joined silhouettes, cut the dark saddle between cylinder highlights.
    # Threshold locally so the cut follows the exposure of this pair.
    x, y, w, h = cv2.boundingRect(contour)
    region = np.zeros((h, w), np.uint8)
    cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
    light = cv2.bitwise_and(gray[y:y+h, x:x+w], region)
    peak = cv2.minMaxLoc(cv2.blur(light, (7, 7)))[1]
    for fraction in (.64, .82, .90):
        cores = cv2.threshold(light, fraction * peak, 255, cv2.THRESH_BINARY)[1]
        if fraction > .64:
            # Bridge small gaps in the highlight caused by print.
            cores = cv2.morphologyEx(cores, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            cores &= region
        cores = cv2.morphologyEx(cores, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        parts = [c for c in _contours(cores) if cv2.contourArea(c) >= minimum ** 2]
        if len(parts) < 2:
            continue
        if len(parts) > 4:
            return
        if fraction > .64:
            # Restore the shaded edges, assigning each pixel of the original
            # silhouette to its closest bright core.
            seeds = np.full_like(region, 255)
            cv2.drawContours(seeds, parts, -1, 0, -1)
            _, nearest = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5)
            parts = [max(_contours(region & (nearest == i).astype(np.uint8)),
                         key=cv2.contourArea) for i in range(1, nearest.max() + 1)]
        for part in parts:
            yield part + np.array([x, y], np.int32)
        return


def find_lying(image, tops):
    """Return (cx, cy, length, width, clockwise degrees from x) in input pixels."""
    scale = min(1.0, 960 / max(image.shape[:2]))
    interpolation = cv2.INTER_AREA if scale == .25 else cv2.INTER_LINEAR
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)
    if len(tops):
        radii = sorted(r for _, _, r in tops)
        diameter = scale * (radii[len(tops) // 2] + radii[(len(tops) - 1) // 2])
        minimum, maximum = .70 * diameter, 1.35 * diameter
    else:
        # Landscape camera range. Portrait close-ups can fill a third of
        # the short dimension with a single body.
        side = max(small.shape[:2])
        minimum, maximum = side * 90 / 3840, side * 330 / 3840
        if small.shape[0] > small.shape[1]:
            maximum = max(maximum, .36 * small.shape[1])

    floor, tint = _white_limits(small, tops, scale)
    blue, _, red = cv2.split(small)
    mask = cv2.inRange(small, (floor, floor, floor), (255, 255, 255))
    mask &= cv2.compare(blue, cv2.subtract(red, tint), cv2.CMP_GE)
    size = 2 * max(1, round(minimum / 6)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    found = []

    def detect(contour, joined=False):
        center, (w, h), angle = cv2.minAreaRect(contour)
        if w > h:
            w, h, angle = h, w, angle + 90
        # A split can leave a narrower strip of a partly overlapped body.
        max_ratio = 2.8 if joined else 2.45
        if not (minimum - 1 <= w <= maximum + 1 and 1.3 * w <= h <= max_ratio * w):
            return None
        area = cv2.contourArea(contour)
        if area < .70 * w * h or area < .90 * cv2.contourArea(cv2.convexHull(contour)):
            return None
        width = max(w, h / 2.45)
        box = cv2.boxPoints((center, (width, h), angle)) / scale
        if any(cv2.pointPolygonTest(box, (float(x), float(y)), True) >= -1.10 * r
               for x, y, r in tops):
            return None
        if not _is_body(image, scale, center, w, h, angle, len(tops) == 0, tint):
            return None
        x, y = center
        return x / scale, y / scale, h / scale, width / scale, (angle + 90) % 180

    for contour in _contours(mask):
        area = cv2.contourArea(contour)
        if area < .9 * minimum ** 2:
            continue
        # Skip uniform tile interiors before sampling patches or splitting.
        x, y, w, h = cv2.boundingRect(contour)
        if area > .9 * w * h and min(w, h) > 6:
            low, high, _, _ = cv2.minMaxLoc(gray[y+2:y+h-2, x+2:x+w-2])
            if high - low < .05 * high:
                continue
        body = detect(contour)
        if body:
            found.append(body)
        elif 2 * minimum ** 2 <= area <= 5 * maximum ** 2:
            # A lone fragment of a larger object is too easy to mistake
            # for a printed body. Require independent evidence for both.
            parts = [detect(part, True) for part in _split(contour, gray, minimum)]
            bodies = [part for part in parts if part is not None]
            if len(bodies) >= 2:
                found.extend(bodies)
    return found
