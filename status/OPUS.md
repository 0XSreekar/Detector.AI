# STATUS: OPUS
State: working (Sonnet's last recheck is running)

## Done
- Contracts, settings, `config.py`, `scene.py`, `session.py`, `main.py`. All modules are joined.
- Codex CLI was not installed. A Claude builder agent did `tasks/CODEX.md` with the same file limits.
- Repository: `0XSreekar/Detector.AI`, given by BOSS, in place of a new `capacitor-qc`.

## What works, and on what it was measured
| Part | Measured on |
|---|---|
| Frame, split, train and demo scripts | The whole chain on 10 drawn videos. 3 of 3 held-out drawn videos counted right |
| 50 count rules | Made-up lid positions: 1,200 random boxes, and 2,400 runs on lid positions read by eye from `box_full_50.jpg`. All right |
| Capacitor reading | 25 of 25 real photos (5 types). Simulated 2.00 and 2.50: 43 right, 68 Amber, 9 not found, 0 wrong of 120 |
| Sticker reading | The one real sticker photo, two sizes, four directions |
| Joined app | A 4K video made from the photos, about 30 frames a second. Lids are faked in the whole-box tests |

## What does not work yet
- **Counting real boxes.** There is no trained model. The app says so and no box can be Green.
- Prints with more than about 6 pixels of blur are not read. The result is Amber.
- A rating we do not make, such as 1.50 or 6.00, gives Amber. `PROJECT.md` asks for Red. It is never Green.

## Known ways to a wrong Green
1. A whole outer row is hidden and exactly 5 loose lids lie in line just past the opposite side. Test left failing.
2. The model reports a false lid within 0.35 of the slot distance from a hidden slot.
3. A box is counted open and taken away, then another box arrives already closed with a matching sticker. Test left failing.
4. A capacitor that the camera never sees is not noticed: the app does not compare the number of capacitors read with 50.
5. The digits on the sticker have no shape check, only those on the capacitor.

## Tests run and their results
| Suite | Result |
|---|---|
| `tests/integration` | 71 passed |
| `tests/antigravity` | 95 passed |
| `tests/codex -m "not phone"` | 156 passed, 1 phone test not run |
| `tests/verify -m "not phone"` | 31 passed, 2 failed (known ways 1 and 3) |

## Not tested
- The phone: `scrcpy` and `adb` are not installed on this Mac, no phone was connected.
- A real belt, real moving capacitors, real light, worn prints, a real photo of touching capacitors.
- Any lid model trained on real pictures. Training on Mac 2 or Colab.
- Red for an unknown rating on a real print.

## Decisions
- `sticker.no_sticker_frames` changed from 15 to 5, because "No sticker" took 11 to 14 s.
- A sticker rating with fewer than two decimals is never Green.
- A video stop makes the current box Amber at best.

## Requests to BOSS
- Phone test, 15 videos and labels (`DATA.md`, part 1).
- Decide on known way 4: should fewer than 50 capacitors read make the box Amber?
