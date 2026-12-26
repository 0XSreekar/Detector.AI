"""Our own trained reader for labels blurred by movement. It finds the place of the rating, then reads its three digits."""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("capqc")
WIDTH, HEIGHT = 960, 512  # the body fills this picture
SMALL = (240, 128)
CUT = (208, 64)  # what the digit network sees of the rating
UNREADABLE = 10  # the eleventh answer for a digit
_TEXT = (0.90, 0.80)  # share of the cut that the text covers, across and down
Zone = Tuple[float, float, float, float]
# A pale or soft digit looks a little like a covered one, so "covered" weighs less by this much in each picture. Measured
# on 720 capacitors with labels that no training has seen: 0.5 gave no wrong one of our ratings on 480 undamaged ones.
_PALE = (0.5, 3.0)
# Pictures of one capacitor share their blur, so they are not independent proofs. With full weight 3 of 950 capacitors
# with unseen labels were read wrong, with 0.5 and 0.3 none.
_WEIGHT = 0.3
# So many of the single pictures must show the whole rating by themselves. Without it a 2.50 seen one digit too far to the
# side ("?25" in 32 of 33 pictures) became 2.25 (found by Sonnet). Costs 13 of 600 readings.
_CLEAN = 0.3
_LOOKS = ((0, 0, 1.0), (3, 0, 1.02), (-3, 1, 0.98), (0, -2, 1.03), (1, 2, 0.97))  # moved and scaled a little


def networks():
    """The two networks without weights. scripts/train_rating.py uses the same ones."""
    import torch
    from torch import nn

    def conv(a, b, step=1, size=3):
        return nn.Sequential(nn.Conv2d(a, b, size, step, size // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())

    class Block(nn.Module):
        def __init__(self, a, b, step=1):
            super().__init__()
            self.m = nn.Sequential(conv(a, b, step), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
            self.d = nn.Conv2d(a, b, 1, step, bias=False) if a != b or step > 1 else nn.Identity()

        def forward(self, x):
            return nn.functional.silu(self.m(x) + self.d(x))

    class Finder(nn.Module):
        """The body -> three corners of the rating's place, and whether the print is upright."""

        def __init__(self):
            super().__init__()
            self.b = nn.Sequential(conv(1, 16, 2, 5), Block(16, 32, 2), Block(32, 32), Block(32, 64, 2), Block(64, 64),
                                   Block(64, 96, 2), Block(96, 96))
            self.f = nn.Sequential(nn.Flatten(), nn.Linear(96 * 8 * 15, 192), nn.SiLU(), nn.Dropout(0.1),
                                   nn.Linear(192, 7))

        def forward(self, x):
            return self.f(self.b(x))

    class Reader(nn.Module):
        """The rating -> three digits, 11 answers each."""

        def __init__(self):
            super().__init__()
            self.b = nn.Sequential(conv(1, 24, 1, 5), Block(24, 48, 2), Block(48, 48), Block(48, 96, 2), Block(96, 96),
                                   Block(96, 96), Block(96, 160, 2), Block(160, 160))
            self.h = nn.Conv2d(160, 48, 1)
            self.f = nn.Sequential(nn.Flatten(), nn.Linear(48 * 8 * 26, 384), nn.SiLU(), nn.Dropout(0.2),
                                   nn.Linear(384, 33))

        def forward(self, x):
            return self.f(self.h(self.b(x))).view(-1, 3, 11)

    return torch, Finder(), Reader()


def _page(body: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """The body in the middle of the training size, not stretched, and its top and height there in shares."""
    gray = cv2.cvtColor(body, cv2.COLOR_BGR2GRAY) if body.ndim == 3 else body
    height = min(HEIGHT, round(gray.shape[0] * WIDTH / gray.shape[1]))
    gray = cv2.resize(gray, (WIDTH, height), interpolation=cv2.INTER_LINEAR)
    above = (HEIGHT - height) // 2
    page = cv2.copyMakeBorder(gray, above, HEIGHT - height - above, 0, 0, cv2.BORDER_REPLICATE)
    return page, above / HEIGHT, height / HEIGHT


def normal(x):
    """The same light and contrast for every picture."""
    return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 4)


class RatingNet:
    """Call it with the cut-out body, one way up. Gives (rating, confidence), or None if it is not sure.
    `find` gives only the place of the rating, for another reader. `look` gives the digits for `Evidence`.
    Its confidence in one picture is low even when it is right (about 0.85), so many pictures must be added up."""

    def __init__(self, path: Path, least: float) -> None:
        self._torch, self._finder, self._reader = networks()
        self._device = "mps" if self._torch.backends.mps.is_available() else "cpu"
        weights = self._torch.load(path, map_location="cpu", weights_only=True)
        for network, name in ((self._finder, "f."), (self._reader, "r.")):
            own = {k[2:]: v.float() if v.is_floating_point() else v for k, v in weights.items() if k.startswith(name)}
            network.load_state_dict(own)
            network.eval().to(self._device)
        self._least = least
        self.look(np.zeros((HEIGHT, WIDTH), np.uint8))  # the first look is slow, so it is done here

    def find(self, body: np.ndarray) -> Tuple[float, Zone]:
        """How sure it is that the print is upright, and the place of "2.50 MFD": left, top, right, bottom as shares."""
        page, above, height = _page(body)
        found = self._run(self._finder, [cv2.resize(page, SMALL, interpolation=cv2.INTER_AREA)])[0]
        a, b, c = found[:6].reshape(3, 2)
        middle, half = (b + c) / 2, np.abs(np.stack([b - a, c - a])).max(0) / 2 * _TEXT
        (left, top), (right, bottom) = middle - half, middle + half
        left, top, right, bottom = np.clip([left, (top - above) / height, right, (bottom - above) / height], 0, 1)
        return float(1 / (1 + np.exp(-found[6]))), (left, top, right, bottom)

    def look(self, body: np.ndarray) -> Tuple[float, np.ndarray]:
        """How sure it is that the print is upright, and the 3 x 11 probabilities of the digits."""
        gray = _page(body)[0]
        found = self._run(self._finder, [cv2.resize(gray, SMALL, interpolation=cv2.INTER_AREA)])[0]
        corners = (found[:6].reshape(3, 2) * [WIDTH, HEIGHT]).astype(np.float32)
        frame, middle = np.float32([[0, 0], [CUT[0], 0], [0, CUT[1]]]), np.float32(CUT) / 2
        cuts = []
        for dx, dy, size in _LOOKS:
            place = ((frame - middle) / size + middle + [dx, dy]).astype(np.float32)
            cuts.append(cv2.warpAffine(gray, cv2.getAffineTransform(place, corners), CUT,
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
        digits = np.exp(self._run(self._reader, cuts))
        return float(1 / (1 + np.exp(-found[6]))), (digits / digits.sum(-1, keepdims=True)).mean(0)

    def _run(self, network, pictures) -> np.ndarray:
        with self._torch.inference_mode():
            batch = self._torch.from_numpy(np.stack(pictures))[:, None].float().to(self._device)
            return network(normal(batch)).cpu().numpy().astype(np.float64)

    def __call__(self, body: np.ndarray) -> Optional[Tuple[str, float]]:
        upright, digits = self.look(body)
        best, sure = digits.argmax(-1), float(digits.max(-1).min())
        if upright < 0.8 or UNREADABLE in best or sure < self._least:
            return None
        return f"{best[0]}.{best[1]}{best[2]}", sure


class Evidence:
    """The digits of one capacitor over many pictures. One blurred picture is a guess, twenty together are not."""

    def __init__(self) -> None:
        self.pictures = 0
        self._singles: Counter = Counter()
        self._log = np.zeros((3, UNREADABLE + 1))

    def add(self, digits: np.ndarray) -> None:
        self._log += np.log(np.clip(digits, 1e-6, 1))
        self._singles[tuple(digits.argmax(-1))] += 1
        self.pictures += 1

    def answer(self, confirmed: bool = False) -> Tuple[Optional[str], float]:
        """The rating and how sure it is, 0 to 1. No rating if a digit cannot be read.

        confirmed: another reader has read this capacitor too, so "covered" may weigh less."""
        if not self.pictures:
            return None, 0.0
        log = self._log.copy()
        log *= _WEIGHT
        log[:, UNREADABLE] -= self.pictures * _PALE[confirmed]
        shares = np.exp(log - log.max(-1, keepdims=True))
        shares /= shares.sum(-1, keepdims=True)
        best, sure = shares.argmax(-1), float(shares.max(-1).min())
        doubtful = not confirmed and self._singles[tuple(best)] < _CLEAN * self.pictures
        return (None if doubtful or UNREADABLE in best else f"{best[0]}.{best[1]}{best[2]}"), sure


def load(cfg: dict) -> Optional[RatingNet]:
    """The trained reader, or None if its file is not there. The app then reads as before."""
    settings = cfg["capacitor"]
    path = Path(settings.get("rating_net", ""))
    if not path.is_file():
        log.warning("The trained rating reader is not there (%s). Blurred labels stay unread.", path)
        return None
    return RatingNet(path, settings["rating_net_confidence"])
