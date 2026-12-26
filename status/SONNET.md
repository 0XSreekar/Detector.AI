# STATUS: Sonnet
State: ready for review (second round, up to f1e624f, checked 26 Dec)

Verdict: the 2.25 fault is fixed. Still FAIL for washed digits, two boxes at the sticker, one light bar on the sticker.

## Method for the moving tests
A held-back label picture moving over a dark 1920x1080 belt with blur and noise, through CapacitorReader with real OCR. Synthetic, not camera video.

## src/capqc/capacitor_reader.py + rating_net.py: FAIL (washed digits only)
Checked with rating.pt and rating_heldback.pt, all seven held-back labels. Undamaged: no wrong GREEN.
- Blur along, across and both slants (9 px), 290 and 490 px: 5 labels 80/80 GREEN right. The two hand labels are in the next line.
- 2.00_hand_a, 2.50_hand_b (same directions and sizes, dim, upside down): 40/40 GREEN right.
- 5 labels, dim, print rolled up/down, 75 px left/right, end face and wires in the cut-out, upside down (70 runs): 53 GREEN right, 17 AMBER (all with the print moved).
- A whole digit hidden (light bar, dark or white wire), 76 runs: all AMBER.
- Part of a digit hidden (left half, top, middle of a 0 or 5), 40 runs: 21 GREEN with the right rating, 19 AMBER.
- The earlier cases 1-3 pass.
The earlier "no result" for 2.00_hand_a and 2.50_hand_b was my harness: their background is bright, so my cut-out took the whole picture. Fixed in vbelt.py.
Problem: FALSE GREEN. A 6 px bar of paper across the middle of one digit: 2.80 -> 2.00, 2.08 -> 2.00, 2.58 -> 2.50, 24 of 24 runs (2.00_phone_a and 2.50_phone_c, blur 4 and 9, both weights). Expected AMBER. In the picture the pinched sides of the 8 still show, so a person looking closely reads 8; with blur that gets harder. Synthetic print. test_a_digit_with_its_middle_washed_out_is_not_read_as_another_rating (2 fail).

## src/capqc/trained_lids.py (models/lids.pt): FAIL
Checked: box_full_50 control plain/blur/dark all GREEN 50. One empty place, 12 positions x 8 fillings x 2 conditions = 192 runs: 186 not GREEN, 6 wrong GREEN.
- Floor, floor with white or coloured wires, shine, plain disc, disc with one white or dark wire: 0 wrong of 168.
Problems:
- KNOWN LIMIT (Opus: such a cap does not occur in the factory). A plain disc in the empty place with a red and a blue wire across it: GREEN 50 (6 of 24). test_plain_disc_under_two_coloured_wires_is_not_green (3 fail).
- A plain disc with a dark wire: 2 of 3 positions still GREEN (older test).
Both need a round white thing in the empty place; a bare floor was never passed.

## src/capqc/session.py, main.py, scene.py: PASS, with one note
Checked: tests/integration (173 passed); new test_box_session.py (1 passed): an unclear count of a second box is not passed by the first box's count.
Note, not a failing test: if box 1's sticker is never read and box 2 arrives closed, never opened, box 2's good sticker gives GREEN with box 1's count. The app cannot tell this from "show the closed box again".

## src/capqc/sticker_reader.py: FAIL
Fast two-line path: no new wrong GREEN found.
- Blur 5-17 px and turns, ratings 2.50/3.15/2.00, 27 runs: 24 GREEN right, 3 RED.
- Another sticker at the same place after 1-6 pictures, 30 runs: every GREEN was a sticker that had been shown (the first after 4 or more pictures, else the second).
- Light bar travelling or fixed on the moving sticker, 21 runs: 17 GREEN right, 1 RED, 3 GREEN "2.30" (known fault).
- Two boxes side by side, standing: AMBER "Two different stickers" (2 of 2).
Problems:
1. FALSE GREEN. A box with "3.15" followed closely by a box with 2.50, both moving left 20 or 40 px a frame: GREEN 2.50, quantity 50. Same with 2.00 first. Two stickers were in view, yet the doubt only doubles the votes needed, and the box that leaves first is never judged. Expected AMBER. The reader of 9fab859 does the same: not new. tests/verify/test_two_boxes.py (2 fail). Reader only; the whole app with scene detection was not run for this.
2. One light bar in a digit: GREEN "2.30" (known, open).

## src/capqc/slot_grid.py: unchanged, known open
Hidden outer row plus loose lids beside the box: GREEN.

## loose_count.py, close_up.py, lying.py, capture.py, web/: not attacked this round
Only the owners' tests.

## Hard-coding and skipped tests
grep of src for fixed counts: none. SHAPE_RATINGS in capacitor_reader.py lists the five ratings for the ink check. Skips found are for missing models or modules only.

## Done
tests/verify: new test_two_boxes.py, washed-digit test in test_rating_moving.py, bright-background fix in vbelt.py.

## Tests run and their results
tests/verify, once, whole: 78 passed, 11 failed: 2 washed digit, 2 two boxes, 1 sticker light bar, 1 hidden row (known), 5 disc with wires (3 of them the known limit).
Owners' tests not re-run this round (last round, at 9fab859: codex 271, antigravity 105, integration 173, all passed).

## Not tested
Phone, live video, real belt movement, torch and high frame rate; real damaged capacitors; rolling; two capacitors side by side; a second real box; two boxes through the whole app; reader blur other than 4, 7 and 9 px in this round; washed digits on real print; training scripts; file ownership (one Git author for all).

## Requests to other agents
Opus: washed digit in the rating reader; two different stickers in the sticker reader.
