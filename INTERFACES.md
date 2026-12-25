# Interfaces

The full code for `src/capqc/contracts.py` and `config/config.yaml` is at the end of this page. Opus creates both files from it first. After that they are frozen.

## Modules

| Module | Main class or function | Owner |
|---|---|---|
| `capture.py` | `open_source(spec, cfg, zoom=None) -> VideoSource` | Codex |
| `ocr_engine.py` | `PrimaryReader`, `BackupReader` | Codex |
| `rating_parser.py` | `parse_capacitor(lines)`, `parse_sticker(lines)` | Codex |
| `capacitor_reader.py` | `CapacitorReader(cfg, primary, backup, rating_net=None)` | Codex |
| `sticker_reader.py` | `StickerReader(cfg, primary, backup)` | Codex |
| `lid_counter.py` | `LidCounter(cfg, detector=None)` | Antigravity |
| `circle_lids.py` | `CircleLidDetector(rows, cols)`, finds lids and holes without a trained model | Codex |
| `slot_grid.py` | `fit_grid(...)`, `assign(...)` | Antigravity |
| `web/` | `create_app(state) -> FastAPI` | Antigravity |
| `scene.py` | `SceneDetector(cfg)` | Opus |
| `session.py` | `BoxSession(cfg)` | Opus |
| `main.py` | Starts everything | Opus |

## The three readers

```python
result = reader.update(frame)   # None or an empty list until a decision is ready
reader.overlays()               # what to draw for the last frame
reader.reset()                  # forget everything, called when a new item arrives
```

- `CapacitorReader.update` returns a **list**. Each capacitor is returned **once**: Green or Red as soon as it is sure, Amber only when it leaves the view or after `capacitor.give_up_frames` pictures.
- `rating_net.py` (Opus) is our trained reader for blurred labels: `rating_net.load(cfg)` gives it, or `None` without `models/rating.pt`. `find(cut)` gives (upright, zone), a call gives (rating, confidence) or `None`.
- `LidCounter.update` returns one `CountResult` or `None`.
- `StickerReader.update` returns one `LabelRead` or `None`. `main.py` calls it only while a closed box is in view, and `finish()` once when the box has left without a result.

All three use frames from the same phone.

## Settings and the lid detector

- `from capqc.config import load_config`. `cfg = load_config()` is a plain nested dict, for example `cfg["lids"]["agree"]`. Every `cfg` argument on this page is this whole dict. `cfg["lids"]["model"]` is an absolute path.
- `LidCounter(cfg, detector=None, sample=None)`. `sample=5` is sample mode: count lids without the grid and compare with 5.
- A detector is any object with `names`, the set of class names it knows, and `detect(image)`, which returns a list of `(name, x, y, r, confidence)` in pixels of the frame. `name` is `"lid"` or `"empty_slot"`. Tests pass in a fake one.
- The app passes `TrainedLids` (`trained_lids.py`, Opus) when `models/lids.pt` is there, else `CircleLidDetector`. `TrainedLids` drops a top without a dark mark: that is shine or a plain cap in a hole.
- With no detector and no model file, `LidCounter(...)` raises `ModelMissing` when it is created.

## `parse_capacitor(lines) -> ParsedCapacitor`

| Text | `rating` | `decimal_unclear` |
|---|---|---|
| `2.50 MFD 440` | `2.50` | `False` |
| `CAP 4.00 MFD 440` | `4.00` | `False` |
| `2.25 MFD` | `2.25` | `False` |
| `250 MFD` | `None` | `True` |
| `440 VAC` | `None` | `False` |
| `-25/85/21 50 Hz 01.2027` | `None` | `False` |

## `parse_sticker(lines) -> ParsedSticker`

| Text | `rating_value` | `quantity` |
|---|---|---|
| `2.50 MFD`, `QTY: 50 No's` | `Decimal("2.50")` | `50` |
| `2.5uF`, `50 pcs` | `Decimal("2.5")` | `50` |
| `2.50 MFD`, `440V, 50 Hz` | `Decimal("2.50")` | `None` |
| `AMCAP CAPACITORS` | `None` | `None` |

The full real sticker: `2.50 MFD`, `±5%, 440V, 50 Hz`, `PPW 440V`, `CAN SIZE : 28x52`, `QTY: 50 No's`, `MRP : Rs 1800 /-`, `MFG : JAN-27`. Compare the sticker with the capacitor by value, so 2.5 equals 2.50.

## Web screen

`main.py` keeps one `AppState`. The screen only reads it.

| Route | Returns |
|---|---|
| `GET /` | The operator screen |
| `GET /video` | Live video as MJPEG with the overlays |
| `GET /state` | JSON from `AppState.snapshot()` |
| `GET /camera` | `{"adjusting", "detecting", "zoom", "min_zoom", "max_zoom"}`. Phone only, else 404. Lives in `main.py` |
| `POST /camera` | JSON with `adjusting`, `detecting` and/or `zoom`. A new zoom restarts the phone video. `detecting` false: picture only, nothing is read or counted |

While adjusting, `last_capacitor` is a test reading (`status` NONE, `reason` "Test reading") from `close_up.py` (Opus): it finds the print anywhere in the 4K picture, zooms in and shows it after 3 equal readings. With fewer than 25 tops, `loose_count.py` (Opus) counts standing tops and lying capacitors (`lying.py`, Codex: `find_lying(image, tops)`; without tops it takes the size from the bodies), while adjusting and while checking. Both are for looking only: they never reach a box result.
| `GET /log` | JSON list of finished boxes, newest first |

## Full code: `src/capqc/contracts.py`

```python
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
```

## Full settings: `config/config.yaml`

```yaml
# All settings live here. Owner: Opus.

ratings:            # exactly as printed on the capacitor
  - "2.00"
  - "2.25"
  - "2.50"
  - "3.15"
  - "4.00"

box:
  quantity: 50
  rows: 10
  cols: 5

capture:
  source: "phone"          # phone, or a path to a video or image
  width: 3840
  height: 2160
  zoom: 3.0                # position A, 75 cm: 3.0. Position B, about 28 cm: 1.0
  codec: "h265"
  bit_rate: 40000000
  port: 27183

capacitor:
  frames: 5
  agree: 4
  min_confidence: 0.80     # below this the backup reader is asked
  min_length_px: 250       # shorter than this is not read, result is AMBER
  white_min_value: 140     # brightness of the white body on the dark belt
  white_max_saturation: 70
  read_length_px: 960      # the body is scaled to this length before reading
  finder: "tiny"           # PP-OCRv6 model that finds the 5% mark
  reader: "small"          # PP-OCRv6 model that reads the rating
  aspect_min: 1.5          # length / width, measured 2.1 to 2.2 on our photos
  aspect_max: 2.8
  lost_after_frames: 10

lids:
  model: "models/lids.pt"
  image_size: 960
  min_confidence: 0.40
  frames: 5
  agree: 4

sticker:
  frames: 5
  agree: 4
  min_confidence: 0.80
  no_sticker_frames: 5

scene:
  work_width: 640
  settle_frames: 4         # frames in a row before the scene changes
  box_min_area: 0.20       # share of the picture covered by the box

web:
  host: "127.0.0.1"
  port: 8000
  video_width: 1280
```
