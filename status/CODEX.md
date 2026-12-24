# STATUS: Codex (Claude builder agent in its place)
State: ready for review

## Done
- `src/capqc/capture.py`: phone through the scrcpy standalone server, video file, or one repeated image
- `src/capqc/ocr_engine.py`: `PrimaryReader(model="small")`, `BackupReader()`
- `src/capqc/rating_parser.py`: `parse_capacitor`, `parse_sticker`
- `src/capqc/capacitor_reader.py`: `CapacitorReader(cfg, primary, backup, finder=None)`. Without `finder` it loads the tiny model itself
- `src/capqc/sticker_reader.py`: `StickerReader(cfg, primary, backup)`

Differences from the task file:
- If the tiny model sees print but no usable 5% mark, the small model searches once more. Without this, `belt_4.00` at 250 pixels stayed AMBER.
- The first frame of a capacitor is only used to learn its speed, then up to 5 frames are read. Without this a fast capacitor was lost during the slow first read.
- Only one slow search for the mark per frame.
- The sticker is read upright and upside down only. RapidOCR turns tall lines itself, so this covers all four directions (tested).
- Added on request of Opus: capacitors that touch give one AMBER, "Capacitors are touching", after 5 read frames.
- Added after Sonnet's three false GREENs, on request of Opus:
  - **Ink check** (`_ink_fits` in `capacitor_reader.py`). The printed digits must match the known shapes of our five ratings, or the frame does not vote. The shapes are the average ink of the 10 rating photos and are stored in the code. Reason: "Rating is damaged, covered or not ours".
  - A sticker rating without two decimals is AMBER, "Rating not clear".
  - Before a sticker is GREEN the other direction is read once. Another rating or quantity there gives AMBER, "Two different stickers".
- The body length limit has a 3% tolerance, because the outline is measured on a small picture.

## Tests run and their results
`/Users/guts/Downloads/qc-venv/bin/python -m pytest tests/codex -m "not phone" -q`
Result on the final code: `156 passed, 1 deselected in 173.17s (0:02:53)`.
Sonnet's `test_goal2_readers.py`, run against this code: `3 passed in 9.14s`.
The "No sticker" tests with `no_sticker_frames` set to 5: `3 passed`. In this clone the setting is still 15.
The deselected test is the phone test. It was **not run**.

Sample photos, real models (Mac with M5, 5 belt photos x 4 sizes, 5 hand photos):

| Check | Result |
|---|---|
| 5 belt photos at full size, 490, 350 and 250 pixels | 20 of 20 right |
| 5 photos in a hand | 5 of 5 right |
| Blank side, base, wire end | Always AMBER |
| Sticker at 640 and 2576 pixels, 4 directions | 8 of 8: 2.50 and 50 |
| QR end and both long sides | RED, "No sticker" |

**Clean prints, this code against the pushed version 2474174.** Everything that was GREEN is still GREEN:

| Check | Pushed | This code |
|---|---|---|
| 5 belt photos x 4 sizes, 5 hand photos | 25 of 25 right | 25 of 25 right |
| Simulated 4K belt video, 800 px/s (about 0.08 m/s) | 5 of 5 right, 0.21 to 0.30 s | 5 of 5 right, 0.22 to 0.33 s |
| Simulated 4K belt video, 1300 px/s (about 0.13 m/s) | 5 of 5 right, 0.22 to 0.60 s | 5 of 5 right, 0.22 to 0.60 s |

The time is from first seen to result. The shapes were made from these same 10 photos, so this is not an independent test. With each photo left out of its own shape, clean prints differed by 0.06 to 0.25 and other ratings by 0.36 or more. The limit is 0.30. 2.25 has only one photo and could not be left out.

**Simulated 2.00 and 2.50**, 120 capacitors, 1 to 6 pixels of blur, random turn, size, noise and light (own script, not in the repo). Complete runs:

| | Right | AMBER | Not found | Wrong |
|---|---|---|---|---|
| This code | 43 | 68 | 9 | 0 |
| Pushed version, same settings | 47 | 64 | 9 | 0 |

So the ink check costs 4 of 47 good reads in blurred pictures. Older runs on older code (400 of all types, 240 and 240 of 2.00 and 2.50) also had 0 wrong. Above 6 pixels of blur nothing was read (0 of 205).

**Damaged digits.** White glare spots of 5 sizes and 3 strengths at 11 places on the digits and the dot, one frame each:

| 3 hand photos (2.00, 2.50, 3.15), 495 frames, complete | Right | AMBER | Wrong |
|---|---|---|---|
| With the ink check | 20 | 475 | 0 |
| Without it | 399 | 90 | 6 (4 of them a rating we make) |

Even a small spot on a digit now gives AMBER. The same spots on the other 7 photos, and wire-like bars on all 10, are **partial**: stopped after about 30 minutes with no wrong read printed and no totals. An earlier version of the rule did let 17 damaged prints through as ratings we do not make (RED, for example "2.75"). The rule was then made stricter.

Belt video at 1960 px/s (about 0.2 m/s), older code only: 4 GREEN right, 1 AMBER.

Times:
- Capacitor: first read 0.12 to 0.30 s, next reads 0.02 to 0.03 s. A blank side takes about 0.33 s per frame, 1.7 s to AMBER.
- Backup reader: first use 1.3 to 2 s, then about 0.03 s.
- Sticker: 0.35 s per frame, 1.5 s to GREEN. **"No sticker" takes 11 to 14 s** with 15 frames of 0.7 to 0.9 s, so about 4 s with 5 (calculated). Checking the other direction adds one read before GREEN (time not measured).
- Video decoding, 4K H.265 through ffmpeg: 136 pictures per second at most, 77 ms delay at 30 per second (file, not a phone).

Failing cases: none in `tests/codex`.

## Not tested
- **The phone. `capture.py` has never run against a real phone, adb or scrcpy**, because they are not installed here. The tests use stand-in programs for adb and scrcpy, with real sockets and a real ffmpeg. The message for "size not supported" relies on the output of `scrcpy --list-camera-sizes`, which was not seen here.
- A real belt, real motion blur, the final camera position and light.
- A worn or damaged print, and a real capacitor of a sixth type. RED was tested on the real 2.00 and 2.50 prints with those two taken off the list.
- Only one sticker photo exists. The sticker digits have no ink check, so a covered digit that still reads as two decimals is not caught.
- A real rating we do not make. RED now needs every digit to have a known shape in its place: first 2, 3 or 4, then 0, 1, 2 or 5, then 0 or 5. **Any other rating, such as 1.50 or 6.00, gives AMBER, not RED.**
- A new print design would give AMBER until its shapes are added.

Known limits:
- Touching capacitors were tested only with pictures put together from 2 belt photos: 7 arrangements of 2 or 3, all one AMBER. No real photo of touching capacitors exists.
- **Four touching in a perfect row have the shape of one capacitor.** They are caught only after another capacitor was read since the last `reset()`. Before that they are treated as one and could be read as one.
- A touching group that is in view for fewer than 6 frames is not reported.
- Before the first capacitor is read, a white object that is not round and is larger than about 1.6 of the smallest readable capacitors can give "Capacitors are touching".
- A capacitor that is never fully inside the picture is not reported.
- Any other white object with the proportions of a capacitor gives an AMBER result.

Command for BOSS, with the phone connected and unlocked:

```
brew install scrcpy && brew install --cask android-platform-tools
cd /Users/guts/Downloads/qc-codex && /Users/guts/Downloads/qc-venv/bin/python -m pytest tests/codex -m phone -s
```

## Requests to other agents
- Opus, `main.py`: call `backup.read_line(...)` once on a blank picture at the start. Otherwise the first doubtful capacitor stops the app for 1 to 2 s and others can be missed.
- Opus, `main.py`: create the reader with `PrimaryReader(cfg["capacitor"]["reader"])`.
- Opus, `main.py`: keep calling `CapacitorReader.update` for `lost_after_frames` frames after a capacitor leaves. Otherwise an unread one is never reported as AMBER.
- Sonnet: give a capacitor at least 6 updates to get AMBER, because the first one is not read.
