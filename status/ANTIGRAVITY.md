# STATUS: Antigravity
State: ready for review

## Done
Implemented Goal 1 (counting sample) and fixed the two defects Opus found when testing Goal 1 for real, touching only Antigravity-owned files:

### Earlier Goal 1 work
- [extract_frames.py](file:///Users/guts/Downloads/qc-antigravity/scripts/extract_frames.py): Extracts sharp, visually distinct full-resolution frames (Laplacian variance + low-res grayscale MAD diversity), reads sequentially on pass 2 for H.265/HEVC index accuracy, supports `--exclude` and `--overwrite` protection, writes `{video_stem}_f{frame_idx:06d}.{ext}` and `manifest.csv`. Finds `src/` itself.
- [split_dataset.py](file:///Users/guts/Downloads/qc-antigravity/scripts/split_dataset.py): Splits YOLO datasets strictly by video ID (via `manifest.csv` when present, or filename suffix stripping including Label Studio hex UUID prefixes), supports `--test-videos` pinning, enforces zero video leakage and at least 2 videos, handles empty-box images with missing `.txt` label files as empty background labels, writes `data.yaml` and `split_summary.json`, and protects existing outputs unless `--overwrite` is passed. Finds `src/` itself.
- [train_lids.py](file:///Users/guts/Downloads/qc-antigravity/scripts/train_lids.py): Trains YOLO26s (`yolo26s.pt`) at `cfg["lids"]["image_size"]` (1280) with `auto` device selection (CUDA -> MPS -> CPU), minimal colour jitter (`hsv_h=0.0`, `hsv_s=0.1`, `hsv_v=0.15`), and no `mosaic`/`mixup`/`copy_paste`. Refuses to overwrite an existing output model without `--overwrite`, then copies `weights/best.pt` to `cfg["lids"]["model"]` (`models/lids.pt`). Finds `src/` itself.
- [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py): Implements `YoloLidDetector` and `LidCounter(cfg, detector=None, sample=None)` following `INTERFACES.md`. Goal 1 sample mode performs sliding-window voting (`agree` out of `frames`); full slot-grid mode raises `NotImplementedError` until Goal 2. Never invents a count.
- [demo_count.py](file:///Users/guts/Downloads/qc-antigravity/scripts/demo_count.py): Live counting demo supporting `--source <video>` and `--source phone` (lazy import of `capqc.capture.open_source`). Finds `src/` itself.

### Defect fixes in this turn
1. [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py): Added `_choose_device()` to pick `'mps'` if `torch.backends.mps.is_available()`, else `'0'` (CUDA device 0) if `torch.cuda.is_available()`, else `'cpu'`. Stored once as `self._device` in `YoloLidDetector.__init__` and passed `device=self._device` to `self._model.predict(...)`.
2. [extract_frames.py](file:///Users/guts/Downloads/qc-antigravity/scripts/extract_frames.py): Added `_threshold_steps()` and `_select_candidates_with_threshold()` (keeping `_select_candidates()` as a wrapper). When Pass 1 at `--diff-threshold` yields fewer than the video's target, it relaxes the threshold step by step down to `0.0`, selecting unused sharp frames spread farthest in time (frame index) from already chosen frames (breaking ties by sharpness) and never picking a frame index twice. Prints a `WARNING:` with exact counts to `stderr` whenever a video misses its target (both in `extract_from_video` and as an overall summary in `run`), and prints an informational line when the threshold was relaxed to meet the target.
3. Added unit tests in [test_lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_lid_counter.py) (`test_yolo_detector_selects_device_once_and_passes_to_predict`) and [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py) (`test_extract_frames_relaxes_threshold_for_slowly_moving_videos`, `test_extract_frames_warns_when_target_missed`).

## Tests run and their results
- Opus ran the 17 earlier tests in `tests/antigravity/` and all 17 passed.
- Opus also tested Goal 1 for real and reported the two defects fixed above (YOLO running on CPU at 339 ms/frame vs 33 ms on `mps` at 1280 px; `extract_frames.py` saving only 13 frames with `--total 40` on 7 slowly moving 3-second videos).
- The new fixes and 3 newly added test functions were **not** run in this session (shell commands are not permitted here).

## Not tested
- `pytest tests/antigravity` after the two defect fixes (for Opus to run).
- `YoloLidDetector` live MPS inference timing after adding `device=self._device`.
- `scripts/extract_frames.py` re-run on the real 7 videos of 3 seconds with `--total 40` (and 12 videos for ~60 frames).
- `YoloLidDetector` against a real `models/lids.pt` checkpoint (not yet trained).
- `scripts/train_lids.py` end-to-end training run on MPS/CUDA.
- `scripts/demo_count.py` live window display and `--source phone` integration with `capqc.capture`.
- Goal 2 items (`slot_grid.py`, full 50-capacitor rules in `lid_counter.py`, `prelabel.py`, `evaluate_lids.py`, `web/`).

## Requests to other agents
- **Opus**: Please re-run `pytest tests/antigravity` to verify the fixes and new tests, then re-test `YoloLidDetector` on `mps` and `scripts/extract_frames.py --total 40` on the 7 slowly moving videos.
