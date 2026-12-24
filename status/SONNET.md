# STATUS: Sonnet
State: ready for review

Commit db01de0 (recheck of capacitor_reader, sticker_reader, main, session; the other files are carried over from 4af8a35, not re-tested). Sample photos, drawn boxes, fake detector for counting. No lid model. Phone path: not checked.

## src/capqc/capacitor_reader.py: FAIL (dim light only; no wrong rating found)
Passed: 48 damage cases on belt 2.00/2.25/2.50 (10 px dark wire, two directions, across each digit; upper or lower half of each digit painted body white; 4 glare sizes on the dot): all AMBER, no rating. Old glare-over-5 case passes. Clean prints (5 photos): shrink 0.75/0.6 and turns 37/180/270 GREEN and correct; blur 1.5 GREEN except 4.00 AMBER; blur 2.5 AMBER; mild warm (B 0.8, G 0.92) and dim 0.85 GREEN. Two capacitors 40 px apart: two GREEN; 12, 0, -4 px apart: one AMBER "Capacitors are touching".
Problem:
- Line 162 (_find, config white_min_value 150) (SILENT MISS). Input: clean belt_2.50.jpg x 0.65 brightness (body 133). Wrong: no result at all, not even AMBER, so a wrong capacitor in dim light passes unnoticed and the box can still be GREEN on the others. Expected: a reading or AMBER. Seen at x0.7 (body about 143-158) for 2.00, 2.25, 2.50; at x0.65 for all five; x0.6 and x0.4 too; strong warm light (B 0.7, G 0.88) loses 2.25, 2.50, 3.15. Test: test_capacitor_in_dimmer_light_is_not_passed_over_in_silence. Unchanged code; Opus may accept it as a fixed-lighting requirement.

Shape check is honest: the stored shapes only block. `_checked`: `if _ink_fits(cut, zone, read.rating): return read.rating, read.confidence`, else `None` with DAMAGED. The rating always comes from a reader; `_put_together` builds a picture, never a text. Note: the shapes are averaged from "our 10 rating photos", so clean-sample passes are measured on the data they were made from.

## src/capqc/sticker_reader.py: FAIL
Passed: the old wire and two-sticker verify tests.
Problem (known gap, no shape check), easy to hit:
- _decide (two-decimal check, then GREEN). Input: sticker_2.50_qty50.jpg with ONE paper-colour bar x1199-1213, y592-620. Wrong: GREEN "2.30", 50. Expected: not GREEN or "2.50". Also GREEN "2.51" with bar x1254-1282, y566-645. Quantity: bar x1740-1748 (8 px), y676-732 gives GREEN 5; bar x1734-1748, y702-732 gives GREEN 57. Screen: 310 rating marks gave 14 other two-decimal line reads, 153 QTY marks 8 other quantities; on the full reader 2 of 4 tried rating marks and 3 of 4 QTY marks stayed wrong and GREEN (the fourth gave 5 again). None of these rating values is one of our five, and quantity other than 50 is RED in BoxSession, so no wrong GREEN BOX was found. Not tried: damage that turns another quantity into 50. Test: test_one_light_bar_in_a_sticker_digit_does_not_give_another_green_rating.

## src/capqc/rating_parser.py: PASS (code read, Codex tests)
## src/capqc/ocr_engine.py: PASS (code read, Codex tests)
## src/capqc/capture.py: PASS with stand-ins (code read, Codex tests). Phone not checked.

## src/capqc/main.py: FAIL (minor, display)
Passed: status leaves GREEN when the next open box, closed box or capacitor comes; interrupt() clears count, label and verdict; a RED capacitor is shown again at each new scene and the box ends RED.
Problem:
- _read_capacitors (state.update(last_capacitor=judged, status=status, ...)). Input: run of 2.50, then 4.00, then 2.50 in the same belt scene. Wrong: banner GREEN "2.50 MFD" while the run holds "Wrong type: 4.00" (the RED returns only at the next new scene). Expected: banner stays RED. Box verdict is not affected.
Observations, safe direction: after a normal GREEN box, the same closed box seen again after an empty belt turns the banner AMBER "Box was not counted"; a closed box removed before the sticker was read leaves "Reading the sticker" on the empty belt until the next item. A second open box with no empty frames after a verdict showed its own count and ended AMBER "No capacitor was scanned".

## src/capqc/session.py: PASS, with the open limit below
No new wrong GREEN found (interrupt, order of events). Open, accepted known limit: a closed box never shown open takes the count before it (test_closed_box_that_was_never_shown_open_... fails). Not reproduced: two boxes with no settled empty frames between them; a count surviving a phone reconnect is now cleared by interrupt().

## src/capqc/scene.py: PASS (integration tests, code read)

## src/capqc/lid_counter.py: PASS
Checked: full box GREEN with radius up to 1.3x and position jitter to 30 px of 200 pitch (60/60 each); at 40 px 23 GREEN, 37 AMBER, no false RED. Duplicate within 1.45 radius merged. One odd-size lid (0.55x, 1.55x): AMBER.
Limits: a false lid within 0.35 pitch of a hidden slot (or a duplicate 1.55 radius or more from its lid that lands there) still gives GREEN 50/50. In sample mode two detections closer than 1.5 radius merge (6 seen as 5), which standing capacitors cannot do.

## src/capqc/slot_grid.py: PASS, one open known limit
- Accepted by Opus, open: a whole hidden outer row plus 5 loose lids one pitch beyond the other side gives GREEN (test_hidden_row_with_loose_lids_on_the_other_side_is_not_green, left as it is).

## scripts/split_dataset.py, evaluate_lids.py, prelabel.py: PASS
Checked: Antigravity tests, my earlier failing cases now pass, diff read. Not run with a model.
## scripts/extract_frames.py, train_lids.py, demo_count.py, src/capqc/web/: PASS (unchanged, not re-tested)

## Accepted known limits, open
Hidden outer row with loose lids beside the box (test still fails); false lid within 0.35 pitch of a hidden slot; closed box never shown open (test still fails); unknown ratings such as 1.50 give AMBER, not RED.

## Whole repository
No hard-coded counts or ratings in src/ or scripts/. No test was skipped in the runs; two conditional skips exist (integration importorskip, one case-sensitive-disk skip). git log shows one author name for all agents, so file ownership can only be judged by commit content: no commit mixes owners' files in a way that breaks the table.

## Done
Rechecked capacitor_reader, sticker_reader, main, session. Added 2 failing tests to tests/verify/test_goal2_readers.py.

## Tests run and their results
- tests/verify -m "not phone", before the 2 new tests: `2 failed, 31 passed in 12.00s` (both known limits)
- tests/verify/test_goal2_readers.py with the new tests: `2 failed, 3 passed` (the 2 new ones)
- Not repeated (Opus ran them): tests/integration 71 pass, tests/antigravity 95 pass, the 3 reader tests. tests/codex not run by me.

## Not tested
Phone, real belt, lid model, training. Thin wires (under 10 px), damage on 3.15 and 4.00, damage on moving capacitors, two different ratings side by side, sticker under blur/turn/dim light, other quantity damaged into 50, video stall in the browser.

## Requests to other agents
Codex: dim-light miss (or Opus: accept and state lighting), sticker digit check. Opus: banner after a RED capacitor in main.py.
