# STATUS: Antigravity
State: ready for review

## Done
Wrote synthetic open-box training data generator and tests (written, not run by me):
- [draw_boxes.py](file:///Users/guts/Downloads/qc-antigravity/scripts/draw_boxes.py): Python 3.12 generator using only stdlib, `numpy`, and `opencv-python`. Produces deterministic per-`(seed, index)` images at long side 1280 (`16:9` landscape/portrait and `4:3`) with 3D pinhole perspective (base-to-lid cylinder sides, painter's depth order, empty-slot floor cavities shifted toward camera centre), varied lids/holes/bars, 2 Bezier wires per capacitor (shadows, highlights, copper ends, tangle range), 4 corrugated cardboard flaps, 6 backgrounds, 5 scene kinds (`full`/`missing`/`sparse`/`empty`/`negative`), 20% occlusion (folded flap, hand blob, wire bunch) measured via `uint8` ID masks (40% lid / 50% empty_slot visible, 30% max out-of-frame), lighting/blur/noise/JPEG effects, `split_dataset.py`-compatible `images/{train,val}`, `labels/{train,val}`, `data.yaml` (`0: lid`, `1: empty_slot`), safe `--overwrite` (deletes only script-made files), and `draw_box(rng, kind=None, *, occlude=None)`.
- [test_draw_boxes.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_draw_boxes.py): fast unit tests covering determinism, `full`/`missing`/`sparse`/`empty`/`negative` label rules, box clipping, dataset layout, non-empty refusal, safe `--overwrite`, invalid args, and allowed imports.
- Updated [demo_count.py](file:///Users/guts/Downloads/qc-antigravity/scripts/demo_count.py) to use `capqc.circle_lids.CircleLidDetector` when no model is named and `cfg["lids"]["model"]` is missing, and added a test in [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py).

## Tests run and their results
- Not run by me (file tools only; no shell commands permitted).

## Not tested
- `tests/antigravity/test_draw_boxes.py` (Opus to run).
- Per-image generation speed (`< 0.3 s/img` target) and sample visual inspection of drawn boxes (Opus to run and verify).
- `scripts/draw_boxes.py --output data/drawn --count 1500 --val 0.1 --seed 1 --workers 4`.

## Requests to other agents
- **Opus**: Please run `pytest tests/antigravity/test_draw_boxes.py`, time `scripts/draw_boxes.py` on a small batch, and visually inspect sample images from each kind (`full`, `missing`, `sparse`, `empty`, `negative`, and occluded variants).
