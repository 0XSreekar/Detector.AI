# Task: Codex (builder)

Read `AGENTS.md`, `PROJECT.md`, `INTERFACES.md` and `src/capqc/contracts.py`. Change only the files you own. Your sandbox has no network and no phone. Packages and models are already installed. Opus commits and pushes for you.

## Order

1. `capture.py`, because the live counting sample needs it
2. `rating_parser.py` and `ocr_engine.py`
3. `capacitor_reader.py`
4. `sticker_reader.py`

## 1. `capture.py`

`open_source(spec, cfg, zoom=None) -> VideoSource`

- `"phone"`: the scrcpy server over USB, as in "Standalone server" in scrcpy's `doc/develop.md`.
  - Use the server file of the installed scrcpy (with Homebrew: `$(brew --prefix)/share/scrcpy/scrcpy-server`) and pass the exact version from `scrcpy --version`. Do not hard-code it.
  - Options: `tunnel_forward=true audio=false control=false cleanup=false raw_stream=true video_source=camera camera_facing=back camera_size=<w>x<h> camera_zoom=<zoom> video_codec=h265 video_bit_rate=<n>`.
  - Decode with an `ffmpeg` subprocess to raw BGR frames.
  - Clear errors for: no `adb`, no phone, phone not authorised, size not supported.
- A path: a video file, or one image repeated. The tests use this.

A reader thread keeps only the newest frame. `close()` stops the thread, ffmpeg and the server.

## 2. `ocr_engine.py`

- `PrimaryReader`: RapidOCR, PP-OCRv6 small, ONNX Runtime. `read(image)` finds and reads lines. `read_line(image)` reads one cropped line without finding text first.
- `BackupReader`: SVTRv2 through OpenOCR: `OpenOCR(task='rec', mode='server', backend='torch')`. The default `mobile` mode is a different, smaller model. Check the signature of the installed version. Loaded on first use. If it cannot load, say so once and return nothing.
- **Trap:** RapidOCR remembers `use_det`, `use_cls` and `use_rec` from the last call. Pass all three on every call, or full reading silently stops working after the first single-line read.

## 3. `rating_parser.py`

Pure functions. Follow the tables in `INTERFACES.md`. OCR may join lines, for example `CAP 4.00 MFD 440`. Digits next to the unit without a dot give `decimal_unclear=True`. Never add the dot. Never turn letters into digits.

## 4. `capacitor_reader.py`

**Find.** Shrink the frame so its long side is 1000 pixels. Keep pixels with HSV value and saturation inside the config limits. Close with 9 x 9, then open with a 31-pixel ellipse, which removes the white wires. Take `minAreaRect` and check length / width. Ignore a body cut off by the edge.

**Track** each body by position, so each capacitor is returned once.

**Read with the fixed-spot method.** Normal reading misses 2.00 and 4.00 on our photos, so do this:

1. Cut out the body, turn it horizontal and scale it to 960 pixels long.
2. Read the whole body once and find the line with `5%`. Try both ways up. The PP-OCRv6 **tiny** model found it on all 5 types and is faster.
3. The rating is directly above that mark. With `w` and `h` as the size of the mark, `cx` its centre and `y0` its top, the zone is:
   - left and right: `cx - 0.98 w` to `cx + 0.98 w`
   - top and bottom: `y0 - 1.75 h` to `y0 + 0.12 h`
4. Read only that zone with `read_line` (small model).
5. Save the zone as a share of the body, and which way is up. In the next frames of the **same** capacitor read only that zone.
6. If the zone stops giving a rating, find the mark again.

**Vote:** `agree` out of `frames`. Ask the backup reader when confidence is low, frames disagree or the dot is unclear.

| Case | Result |
|---|---|
| Known rating | `GREEN` |
| Clear rating that is not in the config list | `RED`, "Unknown rating" |
| No print visible | `AMBER`, "Print not visible" |
| Anything else unclear | `AMBER` |

Read the brand, voltage, tolerance and date from the full read. They never change the result.

## 5. `sticker_reader.py`

The sticker faces up on the closed box. Real example: `samples/sticker_2.50_qty50.jpg`.

1. Read the box in all four directions until a rating **and** a quantity are found.
2. The quantity comes only from `QTY`, `No's`, `NOS` or `pcs`. Never from `50 Hz`.
3. Rating and quantity found: `GREEN`. `BoxSession` does the matching.
4. Only one of them found: `RED`, "Unreadable sticker".
5. Neither found for `no_sticker_frames` frames while a closed box is in view: `RED`, `sticker_found=False`, "No sticker".

## Tests in `tests/codex/`

- All parser cases in `INTERFACES.md`.
- All five `belt_*.jpg` are read correctly, also shrunk so the body is 490, 350 and 250 pixels long.
- Blank side, base and wire end never give `GREEN`.
- A capacitor moving across 30 frames is returned once. Two side by side are returned twice.
- The sticker sample gives 2.50 and 50 at 640 pixels wide and in all four directions.
- `box_qr_end.jpg` and both long sides give "No sticker".
- Mark tests that need the phone with `@pytest.mark.phone`. Write the command for BOSS to run them in `status/CODEX.md`.
