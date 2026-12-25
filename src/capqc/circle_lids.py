"""Training-free detection of bright, circular capacitor tops."""
import cv2
import numpy as np

from capqc.slot_grid import fit_grid


def _peaks(gray, light, hint):
    # Vote toward the bright side. Thinning keeps a blurred edge from
    # getting more votes just because it spans more pixels.
    blur = cv2.GaussianBlur(gray, (5, 5), .8)
    dx = cv2.Sobel(blur, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(blur, cv2.CV_16S, 0, 1)
    y, x = np.nonzero(cv2.Canny(dx, dy, .09*light, .22*light, L2gradient=True))
    if not len(x):
        return None
    u, v = dx[y, x].astype('f'), dy[y, x].astype('f')
    mag = cv2.magnitude(u, v).ravel()
    u /= mag
    v /= mag
    weights = np.minimum(mag / (.35*light), 1)
    x, y = x.astype('f') / 2, y.astype('f') / 2
    h, w = (np.array(gray.shape) + 1) // 2

    # Normalize by circumference. Include smaller sizes for letterboxed views.
    radii = max(gray.shape) * np.geomspace(.0075, .06, 24)
    levels = [None] * len(radii)
    evidence = np.zeros(len(radii))
    start = np.argmin(abs(radii-hint))
    for step, k in enumerate(np.argsort(abs(np.arange(len(radii))-start))):
        r = float(radii[k])
        a = np.rint(x + u*(r/2)).astype(np.int32)
        b = np.rint(y + v*(r/2)).astype(np.int32)
        idx = b.clip(0, h-1)*w + a.clip(0, w-1)
        acc = np.bincount(idx, weights, w*h).reshape(h, w).astype('f')
        sigma = .085*r/2
        score = cv2.GaussianBlur(acc, (0, 0), sigma) * (sigma**2/r)
        pad = int(.4*r)
        score[:pad] = score[-pad:] = 0
        score[:, :pad] = score[:, -pad:] = 0
        i, j = np.nonzero((score > .12) & (score == cv2.dilate(score, None)))
        vals = score[i, j]
        levels[k] = np.column_stack((j*2, i*2, np.full(len(i), r), vals))
        evidence[k] = np.square(np.maximum(vals - .22, 0)).sum()
        # Trust the previous size only if many arcs still agree and neither
        # adjacent scale fits better. Otherwise finish the entire sweep.
        if step == 2 and hint and evidence[start] > 1 and evidence.argmax() == start:
            break

    best = int(np.argmax(evidence))
    if not evidence[best]:
        return None
    pts = np.vstack(levels[max(0, best-1):best+2])
    return pts[np.argsort(-pts[:, 3])]


def _separate(pts, radius):
    kept = []
    while len(pts) and len(kept) < 100:
        kept.append(pts[0])
        d = pts[:, :2] - pts[0, :2]
        pts = pts[(d*d).sum(axis=1) > (1.45*radius)**2]
    return np.array(kept)


_Y, _X = np.mgrid[-26:27, -26:27].astype('f') / 20
_OFFSETS = np.stack((_X, _Y), axis=2)
_D = np.hypot(_X, _Y)
_ANGLES = np.arange(128) * (np.pi/64)
_RAYS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=-1)
_RINGS = (26 + np.arange(11, 26)[:, None, None]*_RAYS).astype('f')


def _arc(gray, white, light, strong):
    # Unroll the rim. Its gradient should point inwards, even when only
    # short arcs remain. A wire cutting across the site rarely does this.
    a = cv2.remap(gray, _RINGS, None, cv2.INTER_LINEAR).astype('f') / light
    w = cv2.remap(white, _RINGS[:8], None, cv2.INTER_LINEAR)
    rim = (a[4:8].mean(0) - a[10:].mean(0) > .09) & (w.mean(0) > 128)
    if strong:
        return rim.mean() > .16
    dx = cv2.Sobel(a, -1, 1, 0, scale=1/8)
    dy = -cv2.Sobel(a, -1, 0, 1, scale=1/8)
    aligned = ((dy > .05) & (np.abs(dx) < .28*dy))[7:12].any(0)
    return aligned.mean() > .29 and (rim & aligned).mean() > .12


def _patches(xy, radii, *images):
    # Sample each disc at the same scale so a wire has a predictable width.
    grid = xy[:, None, None, :] + _OFFSETS * radii[:, None, None, None]
    grid = grid.reshape(-1, 53, 2).astype('f')
    return [cv2.remap(im, grid, None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).reshape(-1, 53, 53)
            for im in images]


class CircleLidDetector:
    """Find capacitor tops in BGR frames. The optional radius is a hint in input pixels."""

    names = {'lid', 'empty_slot'}

    def __init__(self, rows=10, cols=5, radius=None):
        self.rows, self.cols = rows, cols
        self.radius = radius

    def detect(self, image: np.ndarray) -> list[tuple[str, float, float, float, float]]:
        length = max(image.shape[:2])
        scale = min(1600, max(1280, length)) / length
        small = cv2.resize(image, None, fx=scale, fy=scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        light = max(20, int(np.searchsorted(hist.cumsum(), .97*gray.size)))
        pts = _peaks(gray, light, (self.radius or 0)*scale)
        if pts is None:
            return []
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, int(.43*light)), (180, 85, 255))
        strong = _separate(pts[pts[:, 3] > .22], np.median(pts[:12, 2]))
        r = np.median(strong[:, 2])
        self.radius = float(r / scale)
        fit = fit_grid(strong[:, :2], self.rows, self.cols)
        if not fit.ok or not all(1.8*r < s < 2.4*r for s in (fit.spacing_row, fit.spacing_col)):
            return self._sparse(strong, gray, white, light, scale)

        # A wire bundle or a shadow can be as dark as a hole. Look for
        # a broad patch of exposed cardboard in the shadow.
        brown = cv2.subtract(small[:, :, 2], small[:, :, 0])
        brown[(hsv[:, :, 0] < 5) | (hsv[:, :, 0] > 40)] = 0
        # Packed rows and columns can slide. Missing neighbours contribute
        # zero shift so a sparse row stays close to the fitted grid.
        centers = fit.centers
        delta = strong[:, :2] - centers[:, :, None]
        dist = np.linalg.norm(delta, axis=3)
        shifts = strong[dist.argmin(axis=2), :2] - centers
        shifts[dist.min(axis=2) > .45*r] = 0
        centers = centers + .5*(shifts.mean(0) + shifts.mean(1, keepdims=True))
        return self._grid(centers.reshape(-1, 2), r, pts, gray, white, brown, light, scale)

    def _grid(self, centers, r, pts, gray, white, brown, light, scale):
        d = np.linalg.norm(centers[:, None] - pts[None, :, :2], axis=2) / r
        # A wire can make a stronger peak between lids. Prefer peaks close to
        # the lattice, and check the predicted site even if a rim was found.
        reach = np.where(pts[:, 3] > .24, .47, .35)
        score = np.where(d < reach, pts[:, 3] - .16*d**2, 0)
        candidates = pts[score.argmax(axis=1)].copy()
        candidates[score.max(axis=1) == 0, 3] = 0
        disk, rims = _patches(candidates[:, :2], candidates[:, 2], white, gray)
        patches, masks, floor = _patches(centers, np.full(len(centers), r), gray, white, brown)
        core = masks[:, _D < .65].mean(axis=1)/255
        fill = disk[:, _D < .82].mean(axis=1)/255
        texture = rims[:, _D < .6].std(axis=1)/light
        out, holes = [], []
        occupied = np.zeros((self.rows, self.cols), bool)
        for i, (x, y) in enumerate(centers):
            dark = (patches[i] < .38*light).astype(np.uint8)
            width = cv2.distanceTransform(dark, cv2.DIST_L2, 5)[_D < .6].max()/20
            cavity = dark & (floor[i] > .055*light)
            area = cavity[_D < .82].mean()
            frac = dark[_D < .78].mean()
            cx, cy, rad, vote = candidates[i]
            bright = patches[i][_D < .72].mean() / light
            clear = vote > .24
            if (vote and (clear or bright > .53) and texture[i] > .025
                    and core[i] > .22 and fill[i] > .32 and width < .25 and frac < .45
                    and cavity[_D < .65].mean() < .08 and _arc(rims[i], disk[i], light, clear)):
                occupied.flat[i] = True
                out.append(('lid', cx/scale, cy/scale, rad/scale, min(.99, .42+vote)))
            elif (core[i] < .1 and frac > .60 and width > .32 and area > .25
                  and cv2.distanceTransform(cavity, cv2.DIST_L2, 5)[_D < .65].max() > 5
                  and r < x < gray.shape[1]-r and r < y < gray.shape[0]-r):
                holes.append(i)
        # Extrapolating an entire missing edge can put holes outside the box.
        for i in holes:
            row, col = divmod(i, self.cols)
            if occupied[row].any() and occupied[:, col].any():
                x, y = centers[i]
                out.append(('empty_slot', x/scale, y/scale, r/scale, .85))
        return out

    @staticmethod
    def _sparse(pts, gray, white, light, scale):
        patches, masks = _patches(pts[:, :2], pts[:, 2], gray, white)
        patches = patches.astype('f') / light
        fill = masks[:, _D < .8].mean(axis=1)/255
        out = []
        for (x, y, r, v), g, f in zip(pts, patches, fill):
            if min(x, y, gray.shape[1]-x, gray.shape[0]-y) < r:
                continue
            # A horizontal cylinder loses a whole arc on the body side.
            a = cv2.remap(g, _RINGS, None, cv2.INTER_LINEAR)
            rim = a[4:8].mean(0) - a[10:14].mean(0) > .08
            support = np.convolve(np.r_[rim, rim[:31]], np.ones(32), 'valid')
            # A plain white cup lacks the local shadows of sockets and leads.
            core = g[_D < .62]
            if (v > .28 and f > .45 and rim.mean() > .65 and support.min() >= 10
                    and core.mean() > .52 and core.min() < .87*core.mean() and core.std() > .025):
                out.append(('lid', x/scale, y/scale, r/scale, min(.99, .42+v)))
        return out
