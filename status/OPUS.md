# STATUS: OPUS
State: ready for BOSS to test on a moving belt with the phone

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

## Phone test, 25 Dec 2026 (Galaxy S25 FE, Android 17, 3840x2160, 1x)
- Zoom, Adjust and Start work.
- Auto zoom in Adjust: one 2.00 MFD capacitor lying on a box was read live as 2.00 MFD, 440 VAC. First reading about 9 s after the start of the app, then about 0.5 s a look.
- Sample counter (`demo_count.py --sample 5`): 5 of 5, all on real tops.
- Live count in Adjust, 4 standing and 1 lying: 4 in 22 of 22 looks over 12 s, all on real tops.
- **Fault:** in another view with 4 standing and 1 lying it said 5. The fifth circle was on the printed side of a leaning capacitor. So the count is only sure for capacitors that stand upright.
- A capacitor lying inside the open box was not read: the phone focused on the tripod arm in the middle of the picture, so the print was blurred. No rating was shown, which is right. Keep the tripod out of the middle.
- About 27 pictures a second with reading only. With the live count on it was 5 to 16; the video no longer waits for the count and now runs at about 18.
- After Start checking only 2 or 3 of the same 4 standing tops were marked. Cause: the check for shine dropped clean tops with white wires. Fixed for boxes with fewer than 25 tops: a top counts when the trained model and the OpenCV counter both see it. The lying capacitor is now found too (`lying.py`, made by GPT-6.3 Astra).
- After the fix, on 3 real 4K phone pictures of 4 standing and 1 lying: 5 of 5 in both modes. Live at 21:57, with the blank side of the lying one up: 5 of 5 in 30 of 30 looks in Adjust and 20 of 20 in checking, at about 27 and 31 pictures a second. The first live try missed the lying one, because the finder needed the print; Astra fixed it.
- 22:23, box on a blue cloth, tripod out of the middle: 5 of 5 (4 standing, 1 lying) and the label 2.25 MFD, 440 VAC in 60 of 60 looks, 32 pictures a second. BOSS tested it too. Before the count was made steady (7 of 9 pictures must agree), 2 of 40 looks said 6.
- One real 4K picture with 4 lying at angles and 1 standing: 5 of 5 (`lying.py`, second and third version by Astra). In that picture the label inside the box is now read as 2.50 MFD, 440 VAC, by cutting out the place of the rating next to the word CAPACITORS. With 48 changed copies of two pictures (turned, darker, blurred) the first version gave no wrong rating, but it missed most. The present version was not measured that way.
- The label is now also shown after Start checking when a box has fewer than 25 tops. It is for looking only and does not count as read. Seen live at 22:27: 2.25 MFD, 440 VAC about 4 s after Start checking.
- The phone's own Camera app stops our video. Close it. The phone also stopped its camera by itself a second time.
- Live lens zoom: Astra wrote it, branch `lens-zoom` in the clone qc-codex only (17 tests passed). Not joined, not tested on the phone.
- In Adjust the text search slowed the video to about 12 pictures a second. It now rests 1 s after a miss: about 29 to 35 on average, 5 of 5 all the time.
- Once the phone itself stopped its camera ("Camera capture failed") after about 47 s. The app started the video again by itself. Cause not known. On one older, smaller picture (video size, enlarged) 1 of the 4 standing was missed.
- The check for shine still works in a full box. With white wires it can drop real tops there. That gives Amber or Red, not a wrong Green.
- On sample photos the auto zoom gave no wrong rating. The hand photo of 2.00 was never read.

## Moving belt, simulated 25 Dec 2026
Real photos moved over a dark belt through the whole app, at the size seen from about 30 cm, 3 capacitors and the sticker side in each run. Not measured on a real belt. The light sets the blur.

| Speed | Strong light (1/500 s) | Room light (1/100 s) |
|---|---|---|
| 3 cm/s | 3 of 3 capacitors, sticker read | 3 of 3, sticker read |
| 5 cm/s | 3 of 3, sticker read | two runs: 2 of 3 with one Amber, and 3 of 3. Sticker read |
| 10 cm/s | 3 of 3, sticker read | 0 of 3, all Amber, sticker read. **26 Dec: 3 of 3** |
| 20 cm/s | 3 of 3, **sticker not read**. **26 Dec: sticker read** | 0 of 3, **sticker not read**. 26 Dec: 1 of 3 |

- No wrong value, and each capacitor was counted once.
- With white floor tiles beside the cloth the app says "Item is not fully in view" and reads nothing. The belt or cloth must fill the picture.
- From about 55 cm (as on 25 Dec) a moving capacitor is only read without blur. On the patterned cloth it was not seen at all at that size.
- The small side of the box with the sticker was taken for a capacitor, because a closed box had to cover 20% of the picture. Now a white side of 3% or more with the purple and red box print is a box too: right for the one sticker photo at the sizes of 30, 40 and 55 cm and at 60 to 120% light. No sample photo of a capacitor is taken for a box.

## Night of 26 Dec 2026: reading while moving
BOSS asked for the best possible reading of moving capacitors, trained if needed, and for 99.9%. **All numbers below come from real labels with simulated movement, light and noise. Nothing was measured on a real belt.**

What is new:
- `rating_net.py` with `models/rating.pt`: our own reader for blurred labels, trained on this Mac from 14 real labels (`samples/labels`, `scripts/train_rating.py`).
- A capacitor is read as long as it is in view (up to 60 pictures), and the evidence of its pictures is added up.
- Capacitors are found in weak light, beside a white floor and on the flowered cloth.
- The sticker is read as long as the box is in view and judged when it leaves.
- The counting model learned eight wire colours, shine and plain discs (`models/lids.pt`; the one before is `models/lids_before_26dec.pt`).
- `--fast` (120 pictures a second) and `--light` (phone light). Not tried on the phone. Decoding 4K at 120 a second runs 1.9 times as fast as needed on this Mac when nothing else runs.

Moving capacitors through the real reader, random direction, light and noise. The reader for this test had never seen the labels it was tested on:

| Blur in the 4K picture | Read, 25 Dec | Read, 26 Dec | Wrong |
|---|---|---|---|
| All, 0 to 15 pixels | 20 of 180 (11%) | 281 of 360 (78%) | 0 |
| Up to 6 pixels | 20 of 105 | 198 of 210 (94%) | 0 |
| 7 to 15 pixels | 0 of 75 | 83 of 150 (55%) | 0 |

- The rest is Amber, never a wrong rating. Of 300 moving capacitors with a rating that is not ours, none was taken for one of ours (162 Red, 138 Amber).
- The network that is in the app was trained with all 14 labels. In the same test it read 293 of 360, also with 0 wrong, and took none of 300 other ratings for ours. That is not a fair test of reading, but a fair search for wrong ones.
- **Sonnet found a wrong Green in the version before:** a 2.50 whose print lay further to the side than in any training picture was read as 2.25. The networks were trained again with wider positions, and without the text reader at least 30% of the single pictures must now show the whole rating. All 11 of its moving tests pass. In its second attack it found no wrong Green on an undamaged moving capacitor (120 of 120 right in all blur directions).
- Sonnet also found that two boxes with different stickers right behind each other could turn Green. Fixed by Codex: such a pair is always Amber.
- 6 pixels of blur are about 0.6 mm of movement during one exposure at 30 cm distance: 6 cm/s at 1/100 s, 30 cm/s at 1/500 s.
- **99.9% cannot be claimed.** 0 wrong in 1,320 simulated ones means a true share below about 0.25% in this simulation, and Sonnet has shown once that a simulation can miss a case. To show 99.9%, about 3,000 real readings without a mistake are needed.
- The test model without 7 of the labels and all test scripts are in `qc-train-data/night_26dec`.

Counting, the one real full box with new wires drawn in eight colours, 14 boxes each: 107 of 112 exact, 1 Amber, 4 Red with a wrong number, 0 wrong Green. With the model before: 35 of 96 exact. Shine or a plain disc in an empty place was taken for a capacitor in 0 of 40 (after the first training round: 18 of 40).

## Phone test, 26 Dec 2026, on a brown wooden table (1x, normal speed)
- Fault found: the wood has the colour of cardboard, so every view was an open box. The sticker and a single capacitor were never read. Fixed in `scene.py`: brown is a table if it lies around a printed closed box, or runs from edge to edge with nothing large on it, and no capacitor tops stand there.
- A closed box that is larger than the picture is read now, if it shows box print. A bad or half sticker is then tried again, not judged. A Green sticker needs its text clear of the picture's edge.
- A capacitor beside the closed box was taken for a second sticker (Amber). It is hidden from the sticker reader now.
- In an open box, a label is shown also while the count is not clear.
- Live after the fix, one showing each: sticker 2.50 and 50 read, capacitor lying on the wood 2.25 Green, open box 7 standing counted right.
- 2 lying capacitors in that box were not found in the grey light. Fixed by Codex: 2 of 2 in that picture, no new false ones in the sample photos. Not tried live yet.
- Shoes and floor beside the table were taken for capacitors ("Print unclear", "Left the view"). Only the belt or table may be in view.

## Windows and webcam, 26 Dec 2026
- `--source webcam` by Codex, `INSTALL.bat`, `START.bat` and `WINDOWS.md` by Opus. All packages exist for Windows with Python 3.12 (checked with pip, nothing installed).
- **Not tried on a Windows PC or with a real webcam.** The webcam code was tested with a made-up camera only.
- Live phone pictures made smaller: at 1920x1080 the label was read in 3 of 3 and the sticker in 3 of 3, at 1280x720 the label in 0 of 3 and the sticker in 2 of 3.
- Without the graphics chip of the Mac: 75 to 83 ms a picture with a capacitor, 170 ms with a full box.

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
6. A plain white cap lies in a hole with one or two wires across it. From above it looks like a capacitor top. Accepted by Opus: a cap without its two sockets does not occur in the factory.
7. The sticker of box 1 is never read, box 2 arrives already closed and was never opened: its good sticker gives Green with the count of box 1. The app cannot tell this from "show the closed box again".
8. A digit whose middle bar is washed out: 2.80 or 2.08 can look like 2.00, also to a person.

## Tests run and their results
26 Dec 2026, 07:35, everything joined, the networks of that night installed:

| Tests | Result |
|---|---|
| `tests/integration` and `tests/antigravity` | 279 passed |
| `tests/codex -m "not phone"` | 286 passed, 1 phone test not run |
| `tests/codex/test_sticker_reader.py` after the last change | 61 passed |
| `tests/verify` (Sonnet) | 9 failed, all known: washed digit (2), one light bar in a sticker digit (1), hidden outer row with loose lids (1), plain disc with wires in a hole (5) |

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
- On the phone: a full box of 50, a Green box, a belt. The sticker was read live only a few times, always the same one.
- Sonnet has not attacked Adjust, the auto zoom (`close_up.py`) or the live count.
- `--fast` and `--light` on the phone.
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
