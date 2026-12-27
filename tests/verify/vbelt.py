"""A moving, blurred capacitor through the whole CapacitorReader, with the network that never saw these labels."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "scripts")]

from capqc import rating_net  # noqa: E402
from capqc.capacitor_reader import CapacitorReader  # noqa: E402
from capqc.config import load_config  # noqa: E402
from capqc.contracts import Frame  # noqa: E402
import rating_pictures as rp  # noqa: E402

HELD_BACK = ("2.00_hand_a", "2.00_phone_a", "2.50_hand_b", "2.50_phone_b", "2.50_phone_c", "3.15_hand_a", "4.00_hand_a")
_cache, _nets = [], {}


def reader(weights="rating_heldback.pt"):
    from capqc.ocr_engine import BackupReader, PrimaryReader

    cfg = load_config()
    cfg["capacitor"]["rating_net"] = str(ROOT / "models" / weights)
    if not _cache:
        _cache.extend([PrimaryReader(cfg["capacitor"]["reader"]), BackupReader(),
                       PrimaryReader(cfg["capacitor"]["finder"])])
    primary, backup, finder = _cache
    net = _nets.setdefault(weights, rating_net.load(cfg))
    return CapacitorReader(cfg, primary, backup, finder, net)


def label(name, rating=None, damage=()):
    """A held-back label (960 x 510, gray). rating: written instead of its own. damage: functions on the image."""
    gray = cv2.imread(str(rp.LABELS / f"{name}.jpg"), cv2.IMREAD_GRAYSCALE)
    image = gray.astype(np.float32)
    if rating is not None:
        image = rp.Pictures._without_rating(gray)[:510].astype(np.float32)
        maker = _maker()
        width = 164 if len(rating) == 4 else 164 * len(rating) // 4
        if len(rating) == 4:
            line = maker.line(rating, np.random.default_rng(5))
        else:  # longer ratings, for example 12.50
            from PIL import Image, ImageDraw, ImageFont
            font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 140, index=1)
            page = Image.new("L", (int(font.getlength(rating + " MFD")) + 8, 140), 0)
            ImageDraw.Draw(page).text((4, -10), rating + " MFD", font=font, fill=255)
            line = np.asarray(page, np.float32) / 255
        line = cv2.resize(line, (width, 41), interpolation=cv2.INTER_AREA)
        x = 511
        image[150:191, x:x + width] *= 1 - 0.6 * np.clip(line, 0, 1)
    for hurt in damage:
        hurt(image)
    return np.clip(image, 0, 255).astype(np.uint8)


def _maker(found=[]):
    if not found:
        found.append(rp.Pictures(held_back=HELD_BACK))
    return found[0]


def digit_box(index):
    """Left and right column of digit 0..2 of the written rating (x 511..675, y 150..191)."""
    a, b = rp.DIGITS[index]
    return 511 + 164 * a // 600, 511 + 164 * b // 600


def paint(x0, y0, x1, y1, value=None):
    """A bar of light or a white wire: paper colour (or `value`) over part of the print."""
    def hurt(image):
        image[y0:y1, x0:x1] = np.percentile(image[140:205, 420:600], 92) if value is None else value
    return hurt


def body(gray):
    """The label's capacitor alone, everything else black."""
    white = cv2.morphologyEx((gray > 125).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    if cv2.boundingRect(hull)[3] > 500:  # a bright background (2.00_hand_a, 2.50_hand_b): the capacitor's own place
        hull = np.array([[55, 55], [890, 55], [920, 100], [920, 440], [890, 480], [55, 480], [25, 440], [25, 100]])
        hull = hull.reshape(-1, 1, 2).astype(np.int32)
    mask = cv2.fillConvexPoly(np.zeros_like(gray), hull, 1)
    return gray * mask, mask, hull


def frames(gray, count, blur, length=480, upside_down=False, seed=0, speed=18, start=380):
    """1920 x 1080 pictures of the capacitor moving to the right, smeared by `blur` pixels."""
    rng = np.random.default_rng(seed)
    cut, mask, hull = body(gray)
    x, y, w, h = cv2.boundingRect(hull)
    centre, scale = (x + w / 2, y + h / 2), length / w
    kernel = np.ones((1, max(1, round(blur))), np.float32) / max(1, round(blur))
    for i in range(count):
        place = cv2.getRotationMatrix2D(centre, 180 * upside_down + rng.normal(0, 0.8), scale)
        place[:, 2] += np.array([start + speed * i + rng.uniform(-1, 1), 540 + rng.uniform(-2, 2)]) - centre
        small = cv2.warpAffine(cut, place, (1920, 1080), flags=cv2.INTER_AREA).astype(np.float32)
        inside = cv2.warpAffine(mask.astype(np.float32), place, (1920, 1080))
        out = 35 * (1 - inside) + small
        out = cv2.filter2D(out, -1, kernel) + rng.normal(0, 3, out.shape).astype(np.float32)
        yield cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def run(gray, count=50, blur=8, reading=None, **how):
    """Every result of one pass: (status, rating, reason, pictures). The capacitor then leaves."""
    reading = reading or reader()
    reading.reset()
    results, index = [], 0
    empty = np.full((1080, 1920, 3), 35, np.uint8)
    for image in list(frames(gray, count, blur, **how)) + [empty] * 12:
        results += reading.update(Frame(image, index, index / 30))
        index += 1
    return [(r.status.name, r.rating, r.reason, r.frames) for r in results]
