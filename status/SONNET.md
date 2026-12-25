# STATUS: Sonnet
State: ready for review

Commit d4251f5. Rechecked now: circle_lids, scene. session, main, demo_count were checked one commit earlier; other files earlier still. Sample photos with painted changes, drawn scenes, fake readers. No lid model. Phone and real belt: not checked.

## src/capqc/circle_lids.py: PASS, with open limits
Earlier cap-with-rings and glare faults are fixed. Through LidCounter on box_full_50 in a 4K frame:
- Glare on a hole: 8 positions x sigma 30-90 px x peak 180/250/400 (120 cases) and 24 off-centre: all AMBER, 0 GREEN.
- Glare plus 1-2 wires (dark, red, white; 12 or 20 px) on a hole, 36 cases: 0 GREEN. The known glare+wire fault was not reproduced.
- Full box GREEN at brightness 0.6-2.0, +40, gamma 0.6, noise, blur to 2.5, seven turns at 0.7 and 1.5 light; never RED in any case tried. 1 painted hole under the same: RED or AMBER.
Open:
- A painted cap with a dark middle gives a wrong GREEN at 4 or 5 of 5 positions: disc r47=230 with dot r8=90 (5/5); shading r47/36/26 = 235/110/225 (4/5). Dot 140, or the rings and shallow cup, AMBER (5/5). Line: `marked` in _grid. A real cap was not tried.
- Full box is AMBER (safe) at +80 (49; GREEN before this change), +120 (5), gamma 1.6 (46), colour cast B0.8 G0.95 R1.05 (28) or B1.1 R0.85 (46). Casts give the same result on the previous version. A mild cast (0.9/0.98/1.02) is GREEN.

## src/capqc/session.py: PASS
0 and 49 capacitors: RED "Only N of 50", one alarm when the open box arrives, verdict RED. 50 and 51: no alarm, GREEN. 49 then 1 more: GREEN, no second alarm. Two boxes: counts do not carry over. Video stop: stays RED, verdict says it stopped.
Open, known: a closed box never shown open takes the count before it. Such a box with too few capacitors gets no alarm and no "Only N" (AMBER "Box was not counted").

## src/capqc/main.py: PASS
The earlier banner fault (RED capacitor followed by a GREEN one) is fixed in the code read; the banner is RED while the run has a RED.
Observation: the same box out of view for 4 frames or more (settle_frames) and back sounds the alarm again; gaps of 1 and 3 frames do not.

## src/capqc/scene.py: PASS, with open limits
Uniform grey and dim brown surfaces are EMPTY now (tests pass). Sample boxes OPEN_BOX and belts CAPACITOR at 0.5-0.7; blue belt EMPTY under uneven light 0.3-2.0; white box down to 0.45 light (box and belt dimmed together) CLOSED_BOX; white box filling all but 20 px CLOSED_BOX.
Open (same results on the previous version unless said):
- Belt photo scaled to 0.4 in a 4K frame, light 0.6-0.7: EMPTY (capacitor not seen); at 0.5 and 0.6 light 2.25, 2.50, 4.00 also EMPTY. 3.15 at scale 0.4 is EMPTY even at full light.
- Uneven light on other surfaces: grey 100 at 0.4-1.6 gives None; brown (30,35,45) / (40,45,55) gives OPEN_BOX or None. Blue belt not affected.
- A white box edge to edge gives None (not fully in view).

## scripts/demo_count.py: PASS (counter part)
Without models/lids.pt it builds CircleLidDetector; that counter gives GREEN 5 on box_open_5 and RED 4 with one painted out. Window and video input not run.

## src/capqc/capacitor_reader.py: PASS on the earlier dim-light fault (its test now passes); rest carried over
## src/capqc/sticker_reader.py: FAIL (known, open): one light bar in a digit gives GREEN "2.30". No shape check.
## src/capqc/rating_parser.py, ocr_engine.py: PASS (earlier, code read, Codex tests)
## src/capqc/capture.py: PASS with stand-ins. Phone not checked.
## src/capqc/lid_counter.py: PASS (earlier). Known: a false lid within 0.35 pitch of a hidden slot gives GREEN.
## src/capqc/slot_grid.py: PASS, known open: hidden outer row plus loose lids beside the box gives GREEN.
## scripts/split_dataset.py, evaluate_lids.py, prelabel.py, extract_frames.py, train_lids.py, src/capqc/web/: PASS (earlier, not re-tested)

## Accepted known limits, open
Hidden outer row with loose lids; false lid close to a hidden slot; closed box never shown open; unknown ratings give AMBER; sticker digits no shape check; dim light under about 70% can miss capacitors; an unclear capacitor counts as read; brown table looks like an open box.

## Done
tests/verify/test_goal2_no_model.py (15 tests). Rechecked the two fixes.

## Tests run and their results
- Run by Opus on d4251f5, not repeated: integration 117 passed, antigravity 104 passed, codex/test_circle_lids 7 passed, verify 48 passed, 2 failed (hidden outer row, sticker light bar; both accepted).
- Mine: probe scripts with the cases above, no new test files.

## Not tested
Phone, real belt, real holes or caps (all painted), lid model, the alarm sound itself, demo_count window, box sizes other than by scaling the one photo.

## Requests to other agents
Opus: decide whether a cap with a dark middle is an accepted limit; state fixed lighting (no strong colour cast, capacitors not small in the picture) and blue belt.
