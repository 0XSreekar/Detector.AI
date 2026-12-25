# STATUS: OPUS
State: ready for BOSS to test with the phone (connected, running at 1x)

## Done
- Contracts, settings, `config.py`, `scene.py`, `session.py`, `main.py`. All modules are joined.
- A Claude builder agent did `tasks/CODEX.md`, because Codex was not available then. GPT-6.3 Astra (Codex) made `circle_lids.py` until its usage limit was reached. A Claude builder agent then fixed two wrong Greens that Sonnet found (glare in a hole, a white cap in a hole).
- A trained counting model (25 Dec, BOSS asked for it): YOLO26s, 16 rounds on this Mac, 810 drawn boxes and 810 edited copies of the photos (the first 10 rounds without the full-box photo). `trained_lids.py` adds the dark-mark check, and gives Amber where the model and the OpenCV counter disagree about a place. The model and the training scripts are outside Git (`models/lids.pt`, `qc-train-data`).
- Without the model the OpenCV counter is used.
- Fewer than 50 capacitors read before the box: Red with a sound (BOSS decided).
- Repository: `0XSreekar/Detector.AI`, given by BOSS, in place of a new `capacitor-qc`.

## What works, and on what it was measured
| Part | Measured on |
|---|---|
| Frame, split, train and demo scripts | The whole chain on 10 drawn videos. 3 of 3 held-out drawn videos counted right |
| Counting a full box | 300 copies of the one real photo (turned, dimmed, blurred, noise): 265 Green with 50, 35 Amber, 0 Red |
| Missing capacitors | 600 copies of that photo with 1, 2 or 4 holes painted in: 516 Red with the right number, 46 Red with a wrong number, 38 Amber, 0 Green |
| Cardboard over the tops | 240 painted flaps on that photo: all Amber |
| 5-capacitor sample | 150 copies of the one real photo: 148 right, 2 wrong Red |
| Drawn boxes | 180 pictures: no Green and no Red on a full box. 7 of 60 with missing capacitors Red, all others Amber, because the drawn wires hide many tops |
| 50 count rules | Made-up lid positions: 1,200 random boxes, and 2,400 runs on lid positions read by eye from `box_full_50.jpg`. All right |
| Capacitor reading | 25 of 25 real photos (5 types). Simulated 2.00 and 2.50: 43 right, 68 Amber, 9 not found, 0 wrong of 120 |
| Sticker reading | The one real sticker photo, two sizes, four directions |
| Joined app | A 4K video made from the photos, about 30 frames a second, with real counting |

## What does not work yet
- When a capacitor is missing, the Red number can be wrong by one or more, because hidden tops are not counted.
- Many wires over the tops, or a flap: Amber, "Move the wires".
- Dim light: below about 70% of the light in our photos some capacitors are missed without a message.
- Prints with more than about 6 pixels of blur are not read. The result is Amber.
- A rating we do not make, such as 1.50 or 6.00, gives Amber. `PROJECT.md` asks for Red. It is never Green.

## Known ways to a wrong Green
1. A whole outer row is hidden and exactly 5 loose lids lie in line just past the opposite side. Test left failing.
2. The counter reports a false lid within 0.35 of the slot distance from a hidden slot, or on a hole that has strong glare on it and a wire across it.
3. A box is counted open and taken away, then another box arrives already closed with a matching sticker. This now also needs 50 capacitors read.
4. A capacitor that is read twice (lost from view and found again) can hide a missing one in the number read.
5. The digits on the sticker have no shape check. One light bar turned 2.50 into 2.30 or 2.51, and 50 into 5 or 57. All of these end Red, a wrong Red. Damage that turns another rating or quantity into the right one was not found, but is possible. Test left failing.
6. A white cap with a dark spot in its middle lies in a hole. From above it looks like a capacitor top. Accepted by Opus.

## Tests run and their results
| Suite | Result |
|---|---|
| `tests/integration` | 121 passed |
| `tests/antigravity` | 104 passed |
| `tests/codex -m "not phone"` | 163 passed (7 of them new), 1 phone test not run |
| `tests/verify -m "not phone"` | 48 passed, 2 failed (known ways 1 and 5) |

Sonnet, commit 1b692b2: `main.py` PASS, `trained_lids.py` FAIL. No Green for a plain hole at any of the 50 places. One wrong Green: a white disc in a hole with one dark wire across it, at 5 of 50 places (the OpenCV counter: 50 of 50). It stays open: no such thing was seen in a real box. The wrong Red on a full box turned 225 degrees is fixed by the disagreement rule. Sonnet has not checked that rule. Other files: PASS except `sticker_reader.py` (known way 5).

## Trained model against the OpenCV counter
Edited copies of the two training photos, so these numbers are better than real life will be.

| Check | Trained | OpenCV |
|---|---|---|
| Full box, 120 copies | 120 Green | 113 Green, 7 Amber |
| 1, 2 or 4 missing, 240 copies | 237 Red with the right number, 3 Red with a wrong number | 197, 16, 27 |
| Shine or a plain cap painted in a hole, 150 copies | 3 wrong Green | 3 wrong Green |
| 240 painted flaps | 8 Green (7 with nothing covered, 1 with one centre covered), 3 Red, 229 Amber | all Amber |
| 5 loose capacitors with the check, 60 copies | 4 wrong Red (the demo does not use the check) | all right |

Whole app with the trained model, on made videos: full box Green 50/50, one missing Red 49, about 30 pictures a second.

## Not tested
- Phone, 25 Dec, Galaxy S25 FE, Android 17: connected, 3840x2160, about 30 fps, zoom and Adjust/Start work. One open box with 5 loose capacitors at 1x: 4 counted, the fifth was half under the flap. Expected 50, so Red is right. Not tested on the phone: reading a rating, a sticker, a full box, a Green.
- At that height a capacitor would be about 250 pixels long (from the lid size), the smallest the reader accepts. At 1x the phone must come down to about 28 cm above the lids.
- Sonnet has not checked Adjust.
- A real belt, real moving capacitors, real light, worn prints, a real photo of touching capacitors.
- A real box with a capacitor missing. All holes were painted into the photo. Only two real photos of open boxes exist.
- The trained model on a real box that was not in its training. The model that had never seen the full-box photo counted 50 of 50 in it, but was unsure about holes.
- Red for an unknown rating on a real print.

## Decisions
- `sticker.no_sticker_frames` changed from 15 to 5, because "No sticker" took 11 to 14 s.
- A sticker rating with fewer than two decimals is never Green.
- `capacitor.white_min_value` changed from 150 to 140. At 150, three of five types were missed at 70% light. At 135 a hand photo failed.
- After one wrong capacitor the banner stays Red for the whole run.
- The picture is brightened only when an item is in view. Otherwise an empty grey or brown surface looked like a box.
- A video stop makes the current box Amber at best.

## Requests to BOSS
- Phone test with a real full box, then with one capacitor taken out.
