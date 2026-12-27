"""Frozen shared types. Only the Opus chancellor changes this file."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Iterator, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np


class Status(str, Enum):
    GREEN = "GREEN"
    RED = "RED"
    AMBER = "AMBER"
    NONE = "NONE"  # nothing to judge yet


class Scene(str, Enum):
    EMPTY = "EMPTY"
    CAPACITOR = "CAPACITOR"
    OPEN_BOX = "OPEN_BOX"
    CLOSED_BOX = "CLOSED_BOX"


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR uint8
    index: int
    timestamp: float  # seconds, time.monotonic()


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float  # 0 to 1
    polygon: np.ndarray  # 4 x 2 float32, in pixels of the image that was read


@dataclass(frozen=True)
class ParsedCapacitor:
    rating: Optional[str] = None  # exactly as printed, e.g. "2.50"
    unit: Optional[str] = None  # as printed: MFD, uF, µF
    decimal_unclear: bool = False  # digits next to the unit but no dot
    brand: Optional[str] = None
    voltage: Optional[str] = None
    tolerance: Optional[str] = None
    date: Optional[str] = None
    confidence: float = 0.0  # confidence of the line that held the rating


@dataclass(frozen=True)
class ParsedSticker:
    rating_value: Optional[Decimal] = None
    quantity: Optional[int] = None
    raw_text: str = ""
    confidence: float = 0.0


@dataclass(frozen=True)
class CapacitorRead:
    """Final result for one physical capacitor. Returned once."""

    track_id: int
    status: Status  # GREEN: known rating read. RED: rating we do not make. AMBER: not sure
    rating: Optional[str]
    confidence: float
    votes: int  # frames that agreed
    frames: int  # frames that were read
    reason: str
    box: Tuple[int, int, int, int]  # x, y, w, h in frame pixels
    details: ParsedCapacitor = field(default_factory=ParsedCapacitor)
    used_backup: bool = False


@dataclass(frozen=True)
class Lid:
    x: float
    y: float
    r: float
    confidence: float


@dataclass(frozen=True)
class CountResult:
    status: Status
    count: int  # lids seen and matched, plus extra
    expected: int
    missing: Tuple[Tuple[int, int], ...]  # (row, col) from 0, hole was seen
    hidden: Tuple[Tuple[int, int], ...]  # (row, col) from 0, cannot tell
    extra: int  # lids that fit no slot
    votes: int
    frames: int
    reason: str
    lids: Tuple[Lid, ...] = ()


@dataclass(frozen=True)
class LabelRead:
    """GREEN here means "read clearly". Matching against the box is done by BoxSession."""

    status: Status
    sticker_found: bool
    rating_value: Optional[Decimal]
    quantity: Optional[int]
    raw_text: str
    confidence: float
    reason: str
    used_backup: bool = False


@dataclass(frozen=True)
class BoxVerdict:
    box_id: int
    status: Status
    reasons: Tuple[str, ...]
    rating: Optional[str]
    count: Optional[int]
    expected: int
    label_rating: Optional[str]
    label_quantity: Optional[int]
    capacitors_read: int
    finished_at: float  # time.time()


@dataclass(frozen=True)
class Overlay:
    kind: str  # "circle", "polygon" or "text"
    points: Tuple[Tuple[int, int], ...]  # circle: one centre. text: one anchor
    status: Status = Status.NONE
    text: str = ""
    radius: int = 0


@runtime_checkable
class VideoSource(Protocol):
    def frames(self) -> Iterator[Frame]:
        """Yield the newest frame each time. Drop old frames, never build a backlog."""

    def close(self) -> None: ...


@runtime_checkable
class TextReader(Protocol):
    def read(self, image: np.ndarray) -> List[TextLine]:
        """Find and read all lines."""

    def read_line(self, image: np.ndarray) -> Optional[TextLine]:
        """Read one cropped line without searching for text first."""


class ModelMissing(RuntimeError):
    """A trained model file is not there. Shown to the operator, never hidden."""


class SourceError(RuntimeError):
    """The camera or video file cannot be opened or has stopped."""


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class AppState:
    """Written by main.py, read by the web screen. Safe to use from two threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._data: dict = {
            "scene": Scene.EMPTY.value,
            "status": Status.NONE.value,
            "message": "Starting",
            "run_rating": None,
            "capacitors_read": 0,
            "last_capacitor": None,
            "count": None,
            "label": None,
            "verdict": None,
            "fps": 0.0,
            "error": None,
        }
        self._log: List[dict] = []

    def set_frame(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg

    def frame(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def update(self, **values: Any) -> None:
        clean = {}
        for key, value in values.items():
            if hasattr(value, "__dataclass_fields__"):
                value = asdict(value)
            clean[key] = _plain(value)
        with self._lock:
            unknown = set(clean) - set(self._data)
            if unknown:
                raise KeyError(f"Unknown state keys: {sorted(unknown)}")
            self._data.update(clean)

    def add_verdict(self, verdict: BoxVerdict) -> None:
        with self._lock:
            self._log.insert(0, _plain(asdict(verdict)))

    def snapshot(self) -> dict:
        with self._lock:
            return {**self._data, "time": time.time()}

    def log(self) -> List[dict]:
        with self._lock:
            return list(self._log)
