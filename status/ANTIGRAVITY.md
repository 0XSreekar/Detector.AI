# STATUS: Antigravity
State: ready for review

## Done
Implemented Opus's 7 code fixes for the verifier's harder Goal 2 cases (modifying only Antigravity-owned files and leaving item 5 as a documented known limit):

1. [lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/lid_counter.py):
   - `_deduplicate_same_class()` now merges two same-class detections when their centres are closer than `1.5 * mean(r1, r2)` (so duplicates at 1.2 or 1.4 radii merge into the higher-confidence detection, while touching lids ~2 radii apart stay separate).
   - Added `_partition_reliable_lids()`: when there are at least 3 `lid` detections, any lid whose radius is `>= 1.5` times or `<= 0.6` times the median lid radius is flagged as unreliable. (We used `>= 1.5` rather than strict `>` because a tight bounding box spanning two touching circular lids of radius `r` has mean radius `0.25 * (4r + 2r) = 1.5 * r`, matching `test_one_box_over_two_touching_lids_does_not_hide_an_extra` in `tests/verify/test_goal2_count50.py`.)
   - Unreliable lids are excluded before deduplication and grid fitting so they never merge or remove other lids.
   - In sample mode, any frame with an unreliable lid votes unclear (`None`), and any unclear vote in the window prevents a `GREEN` verdict (returning `AMBER` instead).
   - In the 50-count grid mode, added `_slots_touched_by_unreliable()` to mark every slot touched by an unreliable lid as `hidden` for that frame (`reach = max(ur + 0.35 * median_r, 0.5 * min_pitch)`), and any frame with an unreliable lid also prevents a `GREEN` verdict even if it touches no slot. Unreliable lids and touched slots draw `AMBER "?"` overlays.

2. [slot_grid.py](file:///Users/guts/Downloads/qc-antigravity/src/capqc/slot_grid.py):
   - Added `fill_distance: float = 0.35` to `assign()` (keeping `max_distance: float = 0.50`) via `_match_one_class_with_dist()`: lids within `0.35` of slot pitch fill the slot; lids between `0.35` and `0.50` mark the slot `hidden` (not `filled` and not `extra_lids`); lids beyond `0.50` are returned in `extra_lids`.
   - Updated the outermost row/column ambiguity check in `assign()`: an outermost row or column holding no lid is accepted only when every one of its slots has a hole (`edge_slots <= hole_slots`). Otherwise the assignment is marked `ambiguous=True, ok=False`, giving `AMBER` in `LidCounter`.

3. [split_dataset.py](file:///Users/guts/Downloads/qc-antigravity/scripts/split_dataset.py):
   - Added `_same_existing()` and `_is_same_or_under()` using `os.path.samefile` across existing folders and every parent of both paths (catching macOS case-variant folders like `Kase` vs `kase` and nested paths under them, as well as symlinked `images/` and `labels/` folders).
   - Added `_validate_input_files_outside_output()` to refuse when the real resolved path of any input image or label file lies inside the resolved output folder (also checked with `os.path.samefile`).
   - All directory and file safety checks run before any deletion.

4. [evaluate_lids.py](file:///Users/guts/Downloads/qc-antigravity/scripts/evaluate_lids.py):
   - `load_records_from_dataset()` skips images that have no label file instead of treating them as empty boxes, prints how many images were left out, and raises `ValueError` if no labeled images remain. (Existing empty label files are still scored as 0 lids.)

5. [prelabel.py](file:///Users/guts/Downloads/qc-antigravity/scripts/prelabel.py):
   - Records `label_sha256` in `prelabel_summary.json` for each label file written.
   - On `--overwrite`, never overwrites a previously written label file whose content has changed (or lacks a recorded `label_sha256`), keeps the original manifest entry/hash so repeated `--overwrite` runs continue protecting it, and prints how many changed label files were kept.
   - Added `_check_unique_stems()` (called in both `run()` and `prelabel_images()`) to stop with a clear `ValueError` when two images share the same stem (e.g. `a.jpg` and `a.png`, case-folded).

6. Added unit tests covering each fix in:
   - [test_lid_counter.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_lid_counter.py)
   - [test_slot_grid.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_slot_grid.py)
   - [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py)

7. Fixed case mismatch in `test_evaluate_lids_skips_unlabeled_images_and_errors_when_none_left` in [test_scripts.py](file:///Users/guts/Downloads/qc-antigravity/tests/antigravity/test_scripts.py): updated `match="no labeled images left"` to `match="No labeled images left"` to match the actual `ValueError` raised by [evaluate_lids.py](file:///Users/guts/Downloads/qc-antigravity/scripts/evaluate_lids.py) (`"No labeled images left to evaluate in dataset split 'test': <path> ..."`).

## Known limits
- **Hidden outer row plus exactly 5 loose lids lined up one pitch beyond the opposite side** cannot be told apart from a valid full 10 x 5 box by geometry alone. Per Opus's instruction, this was not attempted; `test_hidden_row_with_loose_lids_on_the_other_side_is_not_green` in [test_goal2_count50.py](file:///Users/guts/Downloads/qc-antigravity/tests/verify/test_goal2_count50.py) gives a FALSE GREEN and stays open.

## Tests run and their results
- Opus ran the tests before this change:
  - Antigravity tests: **94 of 95 passed** (only `tests/antigravity/test_scripts.py::test_evaluate_lids_skips_unlabeled_images_and_errors_when_none_left` failed due to the case mismatch between `"no labeled images left"` and `"No labeled images left to evaluate in dataset split 'test': <path>"`).
  - Verifier tests: **passed except** the known limit `test_hidden_row_with_loose_lids_on_the_other_side_is_not_green`, which gives a **FALSE GREEN** and stays open.
- No shell commands were run in this session (not permitted here).

## Not tested
- `test_evaluate_lids_skips_unlabeled_images_and_errors_when_none_left` after this change (Opus to re-run).
- Real YOLO detections on video frames and case-insensitive macOS filesystem checks executed live.

## Requests to other agents
- **Opus**: Please re-run `tests/antigravity/test_scripts.py::test_evaluate_lids_skips_unlabeled_images_and_errors_when_none_left` (expecting 95/95 Antigravity tests to pass). `test_hidden_row_with_loose_lids_on_the_other_side_is_not_green` remains an open known limit (FALSE GREEN).
