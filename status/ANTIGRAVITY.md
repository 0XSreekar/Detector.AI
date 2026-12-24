# STATUS: Antigravity
State: ready for review

## Done
Implemented Goal 1 (counting sample) only, touching only Antigravity-owned files:

- [extract_frames.py](file:///Users/guts/Downloads/qc-antigravity/scripts/extract_frames.py): Extracts sharp, visually distinct full-resolution frames (Laplacian variance + low-res grayscale MAD diversity), reads sequentially on pass 2 for H.265/HEVC index accuracy, supports `--exclude` and `--overwrite` protection, writes `{video_stem}_f{frame_idx:06d}.{ext}` and `manifest.csv`. Finds `src/` itself.
- [split_dataset.py](file:///Users/guts/Downloads/qc-antigravity/scripts/split_dataset.py): Splits YOLO datasets strictly by video ID (via `manifest.csv` when present, or filename suffix stripping including Label Studio hex UUID prefixes), supports `--test-videos` pinning, enforces zero video leakage and at least 2 videos, handles empty-box images with missing `.txt` label files as empty background labels, writes `data.yaml` and `split_summary.json`, and protects existing outputs unless `--overwrite` is passed. Finds `src/` itself.
- [train_lids.py](file:///Users/guts/Downloads/qc-antigravity/scripts/train_lids.py): Trains YOLO26s (`yolo26s.pt`) at `cfg["lids"]["image_size"]` (1280) with `auto` device selection (CUDA -> MPS -> CPU), minimal colour jitter (`hsv_h=0.0`, `hsv_s=0.1`, `hsv_v=0.15`), and no `mosaic`/`mixup`/`copy_paste`. Refuses to overwrite an existing output model without `--overwrite`, then copies `weights/best.pt` to `cfg["lids"]["model"]` (`models/lids.pt`). Finds `src/` itself.
- [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py): Implements `YoloLidDetector` (with `names: set[str]` and `detect(image) -> [(name, x, y, r, confidence)]`) and `LidCounter(cfg, detector=None, sample=None)` following `INTERFACES.md`. Raises `ModelMissing` when no detector and no model file exist, when `'lid'` is missing, or when full count mode (`sample=None`) is given a `'lid'`-only detector. Goal 1 sample mode performs sliding-window voting (`agree` out of `frames`) returning `GREEN` on match, `RED` on mismatch (with `extra`), `AMBER` when frames disagree, and `None` until the first full window. Full slot-grid mode raises `NotImplementedError` until Goal 2. Never invents a count.
- [demo_count.py](file:///Users/guts/Downloads/qc-antigravity/scripts/demo_count.py): Live counting demo supporting `--source <video>` (real-speed OpenCV playback dropping skipped frames with `cap.grab()` when slower) and `--source phone` (lazy import of `capqc.capture.open_source` only when `--source phone` is used). Displays `SAMPLE MODE` banner, lid circles from `counter.overlays()`, large `X / Y` count card (or `-- / Y` while collecting initial frames), status colour, reason, FPS, `q` to quit, and `r` to reset. Finds `src/` itself.
- [test_lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_lid_counter.py) and [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py): Unit tests covering `LidCounter` sample mode, missing model/class errors, voting, low-confidence filtering, overlays, reset, `extract_frames`, `split_dataset`, `train_lids`, and `demo_count` (including verifying `capqc.capture` is not imported at module level).

## Tests run and their results
No tests were run. Shell commands were not permitted in this run.

## Not tested
- `pytest tests/antigravity` has not been executed yet (for Opus to run).
- `YoloLidDetector` against a real `models/lids.pt` checkpoint (not yet trained).
- `scripts/extract_frames.py` on real 4K H.265 `scrcpy` videos.
- `scripts/train_lids.py` end-to-end training run on MPS/CUDA.
- `scripts/demo_count.py` live window display and `--source phone` integration with `capqc.capture`.
- Goal 2 items (`slot_grid.py`, full 50-capacitor rules in `lid_counter.py`, `prelabel.py`, `evaluate_lids.py`, `web/`).

## Requests to other agents
- **Opus**: Please run `pytest tests/antigravity` and review/commit the Goal 1 files.
- **Opus**: Please verify `scripts/extract_frames.py --help`, `scripts/split_dataset.py --help`, `scripts/train_lids.py --help`, and `scripts/demo_count.py --help` when running as `python scripts/<name>.py`.
