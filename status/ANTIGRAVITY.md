# STATUS: Antigravity
State: ready for review

## Done
Updated `_deduplicate_same_class()` in [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py#L109-L131) so it still keeps the highest-confidence detection among overlapping same-class duplicates, while returning the kept detections in the original order the detector gave them (fixing the ordering failure in `test_overlays_and_reset` without modifying the test).

Previously completed in this round (all 6 defects reported by the verifier and Opus, modifying only Antigravity-owned files):

1. [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py):
   - Added `_deduplicate_same_class()` and called it once in `LidCounter.update()` before both sample mode and 50-slot mode: detections of the same class whose centres are closer than one lid radius (`max(r1, r2)`) are collapsed to the highest-confidence detection, while touching neighbouring lids (~2 radii apart) stay separate.
   - Added `_collapse_close_points()` for `fit_grid()` input only, keeping both `lid` and `empty_slot` intact for `assign()` so a slot with both classes is always marked `hidden` (never `filled` and never `missing`) even with many conflicting slots.
   - Updated `overlays()` so conflicted/hidden `empty_slot` detections never draw a misleading `RED "empty"` circle.

2. [split_dataset.py](file:///Users/guts/Downloads/qc-antigravity/scripts/split_dataset.py):
   - Added `_validate_output_dir()` at the start of `run()`, comparing resolved paths (catching symlinks and relative paths) and refusing before any deletion when the output folder is the input folder, contains it, or lies inside its `images/` or `labels/` folder.
   - Refuses with a clear error and non-zero exit when no image in the input folder has a matching `.txt` label file. Partial missing labels remain allowed with a `Warning:` to `stderr` giving the count.

3. [extract_frames.py](file:///Users/guts/Downloads/qc-antigravity/scripts/extract_frames.py) and [prelabel.py](file:///Users/guts/Downloads/qc-antigravity/scripts/prelabel.py):
   - `extract_frames.py`: added `_load_manifest_files()` so `--overwrite` deletes only regular non-symlink files listed in `manifest.csv` directly inside the output directory (plus `manifest.csv` itself), leaving unrelated `.jpg`/`.png` files untouched.
   - `prelabel.py`: records `"preview"` paths in `prelabel_summary.json` when `--save-previews` is used; checks `prelabel_summary.json` on `--overwrite` and refuses to overwrite any existing label or preview file not listed in the manifest (and never deletes unrelated files).

4. [demo_count.py](file:///Users/guts/Downloads/qc-antigravity/scripts/demo_count.py):
   - Added `format_final_summary()` and prints the last settled result (`status`, `count / expected`, `reason`) or `"No result: only N frames were processed"` when the demo exits.
   - Moved `processed += 1` immediately after `counter.update(frame)` so pressing `q`/`ESC` counts the processed frame accurately.

5. [web/\_\_init\_\_.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/web/__init__.py) and [web/index.html](file:///Users/guts/Downloads/qc-antigravity/src/capqc/web/index.html):
   - `/video` resends the newest frame (or placeholder) every 0.5 s (`_KEEPALIVE_INTERVAL_SECONDS = 0.5`) when unchanged, so browsers display a single still JPEG immediately instead of staying black.
   - Switched `.main-grid` to `align-items: stretch` and made `.video-panel` a flex column with `.video-wrap` (`flex: 1 1 auto; min-height: 280px`) and positioned `<img>` so the left video panel fills the height beside the results at 1440 x 900 (keeping `aspect-ratio: 16 / 9` on narrow screens `<= 980px`).
   - Updated the sticker tile to render the rating and `QTY <n>` on two separate `.tile-value-line` elements via `textContent` instead of joining with a separator.

6. Added tests covering all 6 fixes in:
   - [test_lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_lid_counter.py)
   - [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py)
   - [test_web.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_web.py)

## Tests run and their results
- Before the `_deduplicate_same_class()` ordering fix, Opus ran the tests: all other tests passed, the verifier's 19 tests passed, and `test_overlays_and_reset` failed because `_deduplicate_same_class()` returned detections sorted by confidence instead of detector order.
- No tests were run in this session (shell commands are not permitted here).

## Not tested
- `pytest tests/antigravity` after this `_deduplicate_same_class()` ordering fix (Opus to run).
- Live browser rendering of `src/capqc/web/` at 1440 x 900 and single-still-JPEG MJPEG display.
- `scripts/demo_count.py` window display on a real video file.

## Requests to other agents
- **Opus**: Please re-run `pytest tests/antigravity` after the `_deduplicate_same_class()` ordering fix (and verify the live web screen at 1440 x 900 with a single still JPEG if not already done).
