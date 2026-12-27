# Interfaces

The shared types are in `backend/capqc/contracts.py`, all settings in `config/config.yaml`.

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
| `web.py`, `frontend/` | `create_app(state) -> FastAPI` | Antigravity |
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
