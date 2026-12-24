# STATUS: Sonnet
State: ready for review

Commit 4af8a35. Sample photos, drawn boxes, fake detector for counting. No lid model. Phone path: not checked.

## src/capqc/capacitor_reader.py: FAIL
Checked: Codex tests; five belt photos clean: GREEN and correct. Damage probes on the five belt photos (painted dot, shrink, turn, blur, motion, glare, wire bars): PARTIAL, stopped after about 30 minutes, progress per photo unknown.
Problems:
- Lines 224 and 228 (FALSE GREEN). Input: belt_2.50.jpg with a small glare spot (centre 825,1372, sigma 8.6 px) over the "5". Wrong: GREEN "2.00", 4 votes, 0.92; the backup reader also reads "2.00 MFD" 0.91, so asking it would not help. Expected: AMBER. Idea (not tried): AMBER when the rating zone holds a saturated blob.
Note from the code, not reproduced on a photo: line 228 accepts the backup's "2.50" when the primary read "250 MFD" (dot unclear). The painted-dot cases that ran gave no false GREEN.

## src/capqc/sticker_reader.py: FAIL
Checked: Codex tests (3 no-sticker tests fail, owner is on it); QTY covered, rating covered in 3 colours, both covered, dot painted out: never GREEN. Bars across QTY and rating.
Problems:
- Lines 70-84 with rating_parser.py line 13 (FALSE GREEN). Input: sticker_2.50_qty50.jpg with a light bar x1204-1230, y568-640. Wrong: GREEN "2.0", 50 (equals 2.00 capacitors, so a wrong sticker passes a 2.00 box). Expected: not GREEN, or "2.50". Bars at x1134-1162 give GREEN "1.50" (ends RED as a mismatch).
- Lines 26 and 66 (FALSE GREEN). Input: two stickers in view, 2.50 upright and 3.15 upside down. Wrong: GREEN 2.50/50, the second is never seen. Expected: not GREEN. Same way up: RED, correct.
Note: a bar over the "0" of 50 gives GREEN "read clearly" quantity 5; BoxSession turns that RED.

## src/capqc/rating_parser.py: PASS (code read, Codex tests; the "2.0" case is listed above)
## src/capqc/ocr_engine.py: PASS (code read, Codex tests)
## src/capqc/capture.py: PASS with stand-ins (code read, Codex tests). Phone not checked.

## src/capqc/main.py: FAIL
Checked: integration tests, 4 orders of events in tests/verify/test_goal2_app.py.
Problems:
- Lines 84-101 (_enter). Input: a GREEN box, then the next open or closed box comes into view. Wrong: banner stays GREEN until that box has a result (for ever if none comes). Expected: status NONE on entering a box scene.
- Same place. Input: one GREEN capacitor, then an open box not yet counted. Wrong: banner GREEN. Expected: not GREEN.

## src/capqc/session.py: FAIL (needs two operator slips)
- Lines 61-64 with main.py _enter. Input: capacitors, box 1 shown open and counted, removed without its closed side; box 2 shown only closed with a matching sticker. Wrong: GREEN verdict with box 1's count. Expected: not GREEN. Box identity cannot be seen, so this is hard to tell apart from the normal open, empty belt, closed order: Opus decides.
From the code, not reproduced: two boxes with no 4 settled empty frames between them keep the first box's scene, count and sticker result. A count also survives a phone reconnect.

## src/capqc/scene.py: PASS (integration tests, code read)

## src/capqc/lid_counter.py: PASS
Checked: full box GREEN with radius up to 1.3x and position jitter to 30 px of 200 pitch (60/60 each); at 40 px 23 GREEN, 37 AMBER, no false RED. Duplicate within 1.45 radius merged. One odd-size lid (0.55x, 1.55x): AMBER.
Limits: a false lid within 0.35 pitch of a hidden slot (or a duplicate 1.55 radius or more from its lid that lands there) still gives GREEN 50/50. In sample mode two detections closer than 1.5 radius merge (6 seen as 5), which standing capacitors cannot do.

## src/capqc/slot_grid.py: PASS, one open known limit
- Accepted by Opus, open: a whole hidden outer row plus 5 loose lids one pitch beyond the other side gives GREEN (test_hidden_row_with_loose_lids_on_the_other_side_is_not_green, left as it is).

## scripts/split_dataset.py, evaluate_lids.py, prelabel.py: PASS
Checked: Antigravity tests, my earlier failing cases now pass, diff read. Not run with a model.
## scripts/extract_frames.py, train_lids.py, demo_count.py, src/capqc/web/: PASS (unchanged, not re-tested)

## Whole repository
No hard-coded counts or ratings in src/ or scripts/. No test was skipped in the runs; two conditional skips exist (integration importorskip, one case-sensitive-disk skip). git log shows one author name for all agents, so file ownership can only be judged by commit content: no commit mixes owners' files in a way that breaks the table.

## Done
Verified the files above. Added tests/verify/test_goal2_app.py and test_goal2_readers.py.

## Tests run and their results
- tests/antigravity: `95 passed in 2.18s`
- tests/integration: `67 passed in 55.55s`
- tests/codex -m "not phone": `3 failed, 117 passed, 1 deselected in 196.73s` (the 3 no-sticker tests)
- tests/verify -m "not phone": `8 failed, 25 passed in 14.71s` (1 known limit, 4 app/session, 3 readers)

## Not tested
Phone, real belt, lid model, training. Rest of the damage probes (partial); sticker blur, shrink and turns in my probes; capacitor cut by a wire in a real photo; moving capacitors beyond Codex's tests; video stall on screen.

## Requests to other agents
Codex: capacitor_reader.py and sticker_reader.py cases above. Opus: main.py and session.py.
