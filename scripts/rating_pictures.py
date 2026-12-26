"""Training pictures for the blur reader: a real capacitor, any rating in real ink, then movement blur, light and noise.

samples/labels holds real capacitors, upright, 960 x 510, always cut so that the word CAPACITORS is at the same place.
Only the rating differs between the types, so its ink can be moved from one capacitor to another. Ratings that we do not
make are put together from single digits. They teach the reader to read, not to guess one of ours.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LABELS = Path(__file__).resolve().parents[1] / "samples" / "labels"
OURS = ("2.00", "2.25", "2.50", "3.15", "4.00")
WIDTH, HEIGHT = 960, 512
LINE = (600, 140)  # the ink of "2.50 MFD"
DIGITS = ((4, 86), (124, 202), (202, 282))  # columns of the three digits in the line
DOT, UNIT = (86, 124), (284, 600)
PLACE = (592.0, 169.0)  # middle of the rating on the capacitor
SPAN = (200.0, 64.0)  # what the reader sees around it
CUT = (208, 64)
UNREADABLE = 10
_FONTS = (("HelveticaNeue.ttc", 1), ("Supplemental/Arial Bold.ttf", 0), ("Avenir Next.ttc", 0),
          ("Supplemental/DIN Alternate Bold.ttf", 0), ("Supplemental/Verdana Bold.ttf", 0))


def ink(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Brightness as a share of the clean paper around it, and that paper."""
    gray = gray.astype(np.float32)
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)), (0, 0), 12)
    return np.clip(gray / np.maximum(paper, 1), 0, 1), paper


def rating_line(gray: np.ndarray) -> np.ndarray:
    """The rating of a label as one line of ink, 0 paper to 1 full ink, cut to its first and last letter."""
    part = np.clip(cv2.resize(1 - ink(gray)[0][136:200, 496:672], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), 0, 1)
    part /= np.percentile(part, 99.3)
    count, _, stats, _ = cv2.connectedComponentsWithStats((part > 0.45).astype(np.uint8))
    letters = [stats[i] for i in range(1, count) if stats[i][3] > 70 and stats[i][4] > 300]
    top, left = min(s[1] for s in letters), min(s[0] for s in letters)
    bottom, right = max(s[1] + s[3] for s in letters), max(s[0] + s[2] for s in letters)
    line = part[max(0, top - 10):bottom + 12, max(0, left - 10):right + 12]
    return cv2.resize(np.clip(line, 0, 1), LINE)


def _font_digits(digit: str) -> List[np.ndarray]:
    found = []
    for name, index in _FONTS:
        path = Path("/System/Library/Fonts") / name
        if not path.is_file():
            continue
        font, page = ImageFont.truetype(str(path), 146, index=index), Image.new("L", (120, 180), 0)
        draw = ImageDraw.Draw(page)
        x0, y0, x1, y1 = draw.textbbox((0, 0), digit, font=font)
        draw.text((60 - (x0 + x1) / 2, 90 - (y0 + y1) / 2), digit, font=font, fill=255)
        shape = np.asarray(page, np.float32) / 255
        ys, xs = np.nonzero(shape > 0.3)
        shape = cv2.resize(shape[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (66, 112))
        found.append(cv2.copyMakeBorder(shape, 14, 14, 7, 7, cv2.BORDER_CONSTANT))
    return found


class Pictures:
    """`held_back`: names of labels that are not used, to test on them later."""

    def __init__(self, held_back: Tuple[str, ...] = ()) -> None:
        self.bodies, self.lines, self.real, self.rests, self.labels = [], [], {}, [], []
        for path in sorted(LABELS.glob("*.jpg")):
            if path.stem in held_back:
                continue
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            line = rating_line(gray)
            self.lines.append((path.stem[:4], line))
            self.rests.append((line[:, DOT[0]:DOT[1]], line[:, UNIT[0]:]))
            for digit, (a, b) in zip(path.stem[0] + path.stem[2:4], DIGITS):
                self.real.setdefault(digit, []).append(cv2.resize(line[:, a:b], (80, 140)))
            self.bodies.append(self._without_rating(gray))
            self.labels.append((path.stem[:4], cv2.copyMakeBorder(gray, 0, HEIGHT - gray.shape[0], 0, 0,
                                                                  cv2.BORDER_REPLICATE)))
        self.fonts = {digit: _font_digits(digit) for digit in "0123456789"}

    @staticmethod
    def _without_rating(gray: np.ndarray) -> np.ndarray:
        hole = np.zeros(gray.shape, np.uint8)
        hole[142:199, 503:686] = (ink(gray)[0][142:199, 503:686] < 0.965) * 255
        hole = cv2.dilate(hole, np.ones((7, 7), np.uint8))
        hole[201:] = 0  # the 5% below it stays
        clean = cv2.inpaint(gray, hole, 5, cv2.INPAINT_TELEA)
        return cv2.copyMakeBorder(clean, 0, HEIGHT - gray.shape[0], 0, 0, cv2.BORDER_REPLICATE)

    def line(self, rating: str, rng: np.random.Generator) -> np.ndarray:
        own = [line for known, line in self.lines if known == rating]
        if own and rng.random() < 0.6:
            return self._another_print(own[rng.integers(len(own))], rng)
        dot, unit = self.rests[rng.integers(len(self.rests))]
        line = np.zeros(LINE[::-1], np.float32)
        line[:, DOT[0]:DOT[1]], line[:, UNIT[0]:] = dot, unit
        for digit, (a, b) in zip(rating[0] + rating[2:4], DIGITS):
            shapes = self.real.get(digit)
            if not shapes or (self.fonts[digit] and rng.random() < 0.2):
                shapes = self.fonts[digit]
            width, x = int((b - a) * rng.uniform(0.94, 1.05)), max(0, a + int(rng.integers(-3, 4)))
            shape = cv2.resize(shapes[rng.integers(len(shapes))], (width, LINE[1]))
            line[:, x:x + width] = np.maximum(line[:, x:x + width], shape)
        return self._another_print(line, rng)

    @staticmethod
    def _another_print(line: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Thicker, thinner, softer, a little bent, with uneven ink."""
        kind, size = rng.random(), int(rng.integers(2, 6))
        if kind < 0.5:
            line = (cv2.dilate if kind < 0.25 else cv2.erode)(line, np.ones((size, size), np.uint8))
        if rng.random() < 0.5:
            line = cv2.GaussianBlur(line, (0, 0), rng.uniform(0.6, 4))
        height, width = line.shape

        def waves(rows, columns):
            small = rng.normal(0, 1, (rows, columns)).astype(np.float32)
            return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)

        x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        slope = np.float32(rng.normal(0, 0.05))
        line = cv2.remap(line, x + waves(3, 7) * np.float32(rng.uniform(0, 3.5)) + (y - height / 2) * slope,
                         y + waves(3, 7) * np.float32(rng.uniform(0, 3.5)), cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            line = line * np.clip(1 + 0.35 * waves(6, 24), 0.45, 1.3)
        return np.clip(line, 0, 1)

    def picture(self, rng: np.random.Generator, rating: Optional[str] = None, length: Optional[float] = None,
                blur: Optional[float] = None, upside_down: Optional[bool] = None, damage: bool = True):
        """The cut-out body as the app makes it (960 x 512, gray), the place of the rating in it, its digits, upright?

        length: pixels of the capacitor in the camera picture. blur: pixels of movement in the camera picture."""
        image, digits = self.capacitor(rng, rating, damage)
        upside_down = rng.random() < 0.12 if upside_down is None else upside_down
        seen, where = self.seen(image, rng, length, blur, upside_down)
        return seen, where, [UNREADABLE] * 3 if upside_down else digits, not upside_down

    def capacitor(self, rng: np.random.Generator, rating: Optional[str] = None, damage: bool = True):
        """One capacitor with its rating written on it, and the digits that can be read."""
        if rating is None and rng.random() < 0.15:  # a label as it is, without our writing
            rating, image = self.labels[rng.integers(len(self.labels))]
            return image.astype(np.float32), [int(c) for c in rating[0] + rating[2:4]]
        if rating is None:
            last = rng.choice([0, 5]) if rng.random() < 0.6 else rng.integers(10)
            rating = OURS[rng.integers(5)] if rng.random() < 0.5 else f"{rng.integers(10)}.{rng.integers(10)}{last}"
        image = self.bodies[rng.integers(len(self.bodies))].astype(np.float32)
        digits = [int(c) for c in rating[0] + rating[2:4]]
        width = int(164 * rng.uniform(0.96, 1.06))
        height = int(width * LINE[1] / LINE[0] * rng.uniform(0.94, 1.12))
        x, y = int(511 + rng.integers(-4, 5)), int(170 - height / 2 + rng.integers(-3, 4))
        line = cv2.resize(self.line(rating, rng), (width, height), interpolation=cv2.INTER_AREA)
        image[y:y + height, x:x + width] *= 1 - rng.uniform(0.38, 0.72) * np.clip(line, 0, 1)
        if damage and rng.random() < 0.10:
            covered = self._cover_a_digit(image, (x, y, width, height), rng)
            if 0.08 < covered.max() <= 0.28:  # half covered: nobody can say what is right
                return self.capacitor(rng, None, damage)
            digits = [UNREADABLE if share > 0.28 else digit for share, digit in zip(covered, digits)]
        return image, digits

    def seen(self, image: np.ndarray, rng: np.random.Generator, length: Optional[float] = None,
             blur: Optional[float] = None, upside_down: bool = False, way: Optional[float] = None):
        """The capacitor as the camera and the cutting give it, and the place of the rating. way: direction of the blur."""
        image = image.copy()
        # The app cuts the body so that it fills the picture. Seen at an angle, an end or a wire is part of the body too.
        size, aside = WIDTH / 825 * rng.uniform(0.85, 1.07), 22 if rng.random() < 0.5 else 75
        place = cv2.getRotationMatrix2D((512, 243), rng.normal(0, 1.6) + 180 * upside_down, size)
        place[:, 2] += [WIDTH / 2 - 512 + rng.uniform(-aside, aside), HEIGHT / 2 - 243 + rng.uniform(-75, 75)]
        if rng.random() < 0.5:  # a line of light along the capacitor
            rows = np.arange(HEIGHT, dtype=np.float32)[:, None]
            light = np.exp(-((rows - rng.uniform(60, 440)) / rng.uniform(8, 40)) ** 2) * rng.uniform(10, 120)
            image += light * (1 - 0.6 * (1 - ink(np.clip(image, 0, 255))[0]))
        length = length or rng.uniform(210, 680)
        seen = self._camera(np.clip(image, 0, 255), place, length, blur, rng, way)
        cut = np.array([[SPAN[0] / CUT[0], 0, PLACE[0] - SPAN[0] / 2], [0, SPAN[1] / CUT[1], PLACE[1] - SPAN[1] / 2],
                        [0, 0, 1]])
        return seen, (np.vstack([place, [0, 0, 1]]) @ cut)[:2].astype(np.float32)

    @staticmethod
    def _cover_a_digit(image: np.ndarray, box: Tuple[int, int, int, int], rng: np.random.Generator) -> np.ndarray:
        """A wire, a finger, shine or a scratch over one digit. Returns how much of each digit is covered."""
        x, y, width, height = box
        cell = width / LINE[0]
        a, b = DIGITS[rng.integers(3)]
        cx, cy = x + cell * (a + b) / 2 + rng.uniform(-3, 3), y + height / 2 + rng.uniform(-5, 5)
        mask, kind = np.zeros(image.shape, np.float32), rng.random()
        filling = rng.uniform(60, 255)
        if kind < 0.4:
            lean = 300 * rng.uniform(-0.6, 0.6)
            cv2.line(mask, (int(cx - lean), int(cy - 300)), (int(cx + lean), int(cy + 300)), 1, int(rng.uniform(9, 22)))
        elif kind < 0.7:
            axes = (int(rng.uniform(12, 60)), int(rng.uniform(16, 50)))
            cv2.ellipse(mask, (int(cx), int(cy)), axes, rng.uniform(0, 180), 0, 360, 1, -1)
        else:
            up, down = rng.uniform(8, 22, 2)
            cv2.rectangle(mask, (int(cx - 9), int(cy - up)), (int(cx + 9), int(cy + down)), 1, -1)
            filling = cv2.GaussianBlur(image, (0, 0), 25)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.2)
        image[:] = image * (1 - mask) + mask * filling
        return np.array([mask[y + 2:y + height - 2, int(x + cell * a):int(x + cell * b)].mean() for a, b in DIGITS])

    @staticmethod
    def _camera(image: np.ndarray, place: np.ndarray, length: float, blur: Optional[float],
                rng: np.random.Generator, way: Optional[float] = None) -> np.ndarray:
        """Small as in the camera picture, moved, out of focus, sharpened, dark, noisy, compressed, and made big again."""
        scale = length / WIDTH
        size = (max(8, int(WIDTH * scale)), max(8, int(HEIGHT * scale)))
        small = cv2.warpAffine(image, place * scale, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        blur = (0 if rng.random() < 0.12 else rng.uniform(0, 0.030 * length)) if blur is None else blur
        if blur > 0.6:
            way, half = rng.uniform(0, np.pi) if way is None else way, int(np.ceil(blur / 2)) + 1
            path = np.zeros((8 * half + 4,) * 2, np.float32)
            middle = path.shape[0] / 2 - 0.5
            step = 2 * blur * np.array([np.cos(way), np.sin(way)])
            ends = [tuple(np.round((middle + s * step) * 8).astype(int).tolist()) for s in (-1, 1)]
            cv2.line(path, *ends, 1, 3, cv2.LINE_AA, 3)
            path = cv2.resize(path, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            small = cv2.filter2D(small, -1, path / path.sum(), borderType=cv2.BORDER_REPLICATE)
        if rng.random() < 0.7:
            small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.3, 1.15))
        if rng.random() < 0.35:
            small = small + (small - cv2.GaussianBlur(small, (0, 0), 1.2)) * rng.uniform(0.3, 1.4)
        across = np.linspace(-1, 1, size[0], dtype=np.float32)[None]
        down = np.linspace(-1, 1, size[1], dtype=np.float32)[:, None]
        small = small * (rng.uniform(0.45, 1.12) + across * rng.uniform(-0.12, 0.12) + down * rng.uniform(-0.2, 0.2))
        small = 255 * np.power(np.clip(small, 0, 255) / 255, rng.uniform(0.8, 1.25))
        grain = cv2.GaussianBlur(rng.normal(0, 1, small.shape).astype(np.float32), (0, 0), rng.uniform(0.3, 0.9))
        small = np.clip(small + grain * rng.uniform(0, 11), 0, 255).astype(np.uint8)
        if rng.random() < 0.7:
            packed = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 96))])[1]
            small = cv2.imdecode(packed, cv2.IMREAD_GRAYSCALE)
        return cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


if __name__ == "__main__":  # a sheet to look at: python scripts/rating_pictures.py sheet.jpg
    import sys

    maker, rng, rows = Pictures(), np.random.default_rng(3), []
    for _ in range(24):
        seen, where, digits, _ = maker.picture(rng)
        shown = cv2.cvtColor(seen, cv2.COLOR_GRAY2BGR)
        corners = cv2.transform(np.float32([[[0, 0], [CUT[0], 0], [CUT[0], CUT[1]], [0, CUT[1]]]]), where)[0]
        cv2.polylines(shown, [corners.astype(int)], True, (0, 0, 255), 3)
        cv2.putText(shown, str(digits), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 0, 0), 4)
        rows.append(cv2.resize(shown, (480, 256)))
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(rows[i:i + 4]) for i in range(0, 24, 4)]))
