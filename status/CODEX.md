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
- The body length limit has a 3% tolerance, because the outline is measured on a small picture.

## Tests run and their results
`/Users/guts/Downloads/qc-venv/bin/python -m pytest tests/codex -m "not phone" -q`
Result on the final code: `120 passed, 1 deselected in 123.71s`. The deselected test is the phone test. It was **not run**.

Sample photos, real models (Mac with M5, 5 belt photos x 4 sizes, 5 hand photos):

| Check | Result |
|---|---|
| 5 belt photos at full size, 490, 350 and 250 pixels | 20 of 20 right |
| 5 photos in a hand | 5 of 5 right |
| Blank side, base, wire end | Always AMBER |
| Sticker at 640 and 2576 pixels, 4 directions | 8 of 8: 2.50 and 50 |
| QR end and both long sides | RED, "No sticker" |

Simulated capacitors made from the 10 rating photos, with random turn, size, blur, noise and light (own script, not in the repo). "Wrong" is any GREEN or RED with a different rating.

| Run | Right | AMBER | Not found | Wrong |
|---|---|---|---|---|
| 400, all types, 0 to 12 pixels of blur | 106 | 286 | 8 | 0 |
| 240, only 2.00 and 2.50, 1 to 6 pixels of blur | 97 | 135 | 8 | 0 |

Both runs were made **before the last changes** to tracking and search order (the 400 run also before a voting fix). A third run on the final code was stopped before it finished, so it has no result.
Above 6 pixels of blur nothing was read: 0 of 205. From 3 to 6 pixels 61 of 234 were read, both runs together.

Simulated 4K belt video through `capture.py`, 5 capacitors of 490 pixels, blur for 1/500 s:

| Speed | Result | Time from first seen to result |
|---|---|---|
| 800 px/s (about 0.08 m/s) | 5 GREEN, all right | 0.22 to 0.33 s |
| 1300 px/s (about 0.13 m/s) | 5 GREEN, all right | 0.24 to 1.09 s |
| 1960 px/s (about 0.2 m/s) | 4 GREEN right, 1 AMBER | 0.36 to 1.52 s, AMBER 2.66 s |

Times:
- Capacitor: first read 0.12 to 0.30 s, next reads 0.02 to 0.03 s. A blank side takes about 0.33 s per frame, 1.7 s to AMBER.
- Backup reader: first use 1.3 to 2 s, then about 0.03 s.
- Sticker: 0.35 s per frame, 1.5 s to GREEN. **"No sticker" takes 11 to 14 s** (15 frames of 0.7 to 0.9 s).
- Video decoding, 4K H.265 through ffmpeg: 136 pictures per second at most, 77 ms delay at 30 per second (file, not a phone).

Failing cases: none in `tests/codex`.

## Not tested
- **The phone. `capture.py` has never run against a real phone, adb or scrcpy**, because they are not installed here. The tests use stand-in programs for adb and scrcpy, with real sockets and a real ffmpeg. The message for "size not supported" relies on the output of `scrcpy --list-camera-sizes`, which was not seen here.
- A real belt, real motion blur, the final camera position and light.
- A worn or damaged print, and a real capacitor of a sixth type. RED was tested with made-up reading results only.
- Only one sticker photo exists.

Known limits:
- Two capacitors that touch are seen as one shape, usually with the wrong proportions, and then **ignored without a message**.
- A capacitor that is never fully inside the picture is not reported.
- Any white object of the right proportions gives an AMBER result.

Command for BOSS, with the phone connected and unlocked:

```
brew install scrcpy && brew install --cask android-platform-tools
cd /Users/guts/Downloads/qc-codex && /Users/guts/Downloads/qc-venv/bin/python -m pytest tests/codex -m phone -s
```

## Requests to other agents
- Opus, `main.py`: call `backup.read_line(...)` once on a blank picture at the start. Otherwise the first doubtful capacitor stops the app for 1 to 2 s and others can be missed.
- Opus, `main.py`: create the reader with `PrimaryReader(cfg["capacitor"]["reader"])`.
- Opus, `main.py`: keep calling `CapacitorReader.update` for `lost_after_frames` frames after a capacitor leaves. Otherwise an unread one is never reported as AMBER.
- Opus, `config.yaml`: `sticker.no_sticker_frames: 15` means 11 to 14 s. 5 would be about 4 s. Your decision.
- Sonnet: give a capacitor at least 6 updates to get AMBER, because the first one is not read.
