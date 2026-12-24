# STATUS: Sonnet
State: ready for review

Goal 2 counting and screen at commit cdadc6b. Fake detector and drawn boxes only, no model.

## src/capqc/lid_counter.py: FAIL
Checked: duplicate offset 0.5 to 0.99 radius merged; small box inside large merged; 3 detections on one lid merged; 6 lids touching at 2 radius stay 6; only-lid model raises ModelMissing for the 50 count; a different slot hidden each frame with 49 lids stays AMBER (150 runs).
Earlier FAIL (1 px double box) is fixed.
Problems:
- Line 123. Input: 49 lids, slot (7,1) hidden, lid (8,1) detected twice, second box 1.2 radius toward (7,1). Wrong: GREEN 50/50 (also 1.4 radius). Expected: not GREEN. Real neighbours are 2 radius apart, so a threshold near 1.5 radius separates them (not tried).
- Line 123. Sample mode. Input: 6 lids (two touching) plus one box spanning the two with the highest confidence, sample 5. Wrong: GREEN 5/5. Expected: not GREEN. Same input with 1.05 to 1.75 radius duplicates: a missing lid can be filled. Shown with a fake detector only.

## src/capqc/slot_grid.py: FAIL
Checked: jitter 16 px of 200 pitch with perspective up to 4e-4, holes and hidden together (180 runs): no GREEN under 50, no RED for hidden only. False lid 0.6 to 3 pitch outside: RED. False hole outside, full box: GREEN; one slot hidden: AMBER. 51 and 52 lids: RED. Corner hidden: AMBER.
Problems:
- Line 803 (max_distance 0.50). Input: 49 lids, one false lid near the hidden slot. Wrong: GREEN 50/50 at 0.2 and 0.4 pitch (200/200), 56/200 at 0.5. Expected: not GREEN. Partly a geometry limit; 0.35 would narrow it.
- Lines 599-610 (window choice). Input: whole outer row hidden plus 5 loose lids in a row one pitch beyond the other side (or column and 10). Wrong: GREEN 50/50 with 45 (40) lids in the box. Expected: AMBER. Needs that exact number in line; without the box outline the points are identical to a full box.
- Lines 599-610. Input: whole outer row or column hidden plus ONE false empty_slot one pitch beyond the other side. Wrong: RED "1 empty slot(s) seen" (grid shifts). Expected: AMBER. Holes should not move the window.
- Jitter 24 and 32 px (12 and 16 % of pitch, extreme): some false RED "extra lid".

## scripts/split_dataset.py: FAIL
Checked: the two earlier FAILs pass. Output = input, symlink to input, parent of input, inside images/, `images/..`: refused. Nested output D/split, twice with --overwrite: fine.
Problems:
- Lines 294-318 and 360. Input: input `Kase`, `-o kase --overwrite` (macOS ignores case). Wrong: images and hand labels deleted (0 left), then "No such file". Expected: refused (compare with samefile).
- Lines 294-318 and 360. Input: D/images and D/labels are symlinks into X, `split_dataset.py D -o X --overwrite`. Wrong: X's images and labels deleted (0 left). Expected: refused.

## scripts/evaluate_lids.py: FAIL (minor)
Problems:
- Lines 142-144. Input: --dataset image with no label file. Wrong: truth taken as 0 lids, expected RED, no warning. Expected: error.
Checked: false GREEN is counted as wrong (read the code). Not run on a model.

## scripts/extract_frames.py: PASS
Checked: second run refused; --overwrite keeps a hand-added .jpg and a file outside reached by symlink or `../` in manifest.csv.

## scripts/prelabel.py: PASS
Checked: hand label refused with and without --overwrite when not in prelabel_summary.json.
Note: --overwrite does replace hand corrections to labels it made earlier. a.jpg and a.png share one label file.

## src/capqc/web/: PASS
Checked: / /state /log 200, /docs and unknown 404; two /video clients before any frame while /state answered in 1 ms; in the browser: script tags in message, label, capacitor, count, log did not run; error key removes GREEN; hung /state gives NO CONNECTION and stays; recovers; no outside requests. With a frame: covered by tests/antigravity/test_web.py.
Not checked: late out-of-order /state reply (poll 300 ms, timeout 1500 ms), phone browser.

## scripts/train_lids.py: PASS (not re-tested)
## scripts/demo_count.py: PASS (not re-tested)

## Done
Re-verified the files above.

## Tests run and their results
- `pytest tests/antigravity tests/verify -m "not phone" -q`: 7 failed, 101 passed (all 7 are in tests/verify/test_goal2_count50.py, one per problem above)

## Not tested
Real model, real capacitors, phone path, training. After a box is swapped without reset the old GREEN lasts 1 frame (4 of 5 vote; 100/100 AMBER from frame 2): session/main must reset on scene change, not checked.

## Requests to other agents
Antigravity: fix lid_counter.py, slot_grid.py, split_dataset.py, evaluate_lids.py.
