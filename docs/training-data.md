# What BOSS records

**First choose the camera position (`getting-started.md`).** Record everything from that position and with the same command as live use, so training and live pictures match.

If you use position B, change `--camera-zoom=3` to `--camera-zoom=1` in every command.

## 1. Counting sample: 5 capacitors, today

1. Put the box straight under the phone, its long side along the long side of the picture. Strong light from both sides.
2. Record 15 videos, moving the box slowly:

   | Videos | Capacitors in the box |
   |---|---|
   | 5 | All 5 |
   | 8 | 1 to 4 |
   | 2 | None |

   ```bash
   mkdir -p data/raw/box
   scrcpy --video-source=camera --camera-facing=back --camera-size=3840x2160 --camera-zoom=3 --video-codec=h265 --video-bit-rate=40M --no-audio --time-limit=10 --record=data/raw/box/box_01_count5.mp4
   ```

   Change the number and the count in the file name each time.
3. Wires up. Change the places: some touching, some apart, some in corners. Let the wires cross the lids in about half the videos.
4. Keep 3 videos out of training: one with 5, one with 3 or 4, one empty. **Show the sample on these.**
5. Run `scripts/extract_frames.py` on the other 12 and pick about 60 frames.
6. Label 30 frames on each Mac in CVAT or Label Studio. One class, `lid`: the round top only, not the side. Label a lid even when a wire crosses it. Export in YOLO format.
7. Put both exports together on Mac 2, run `scripts/train_lids.py`, and send `models/lids.pt` to Mac 1.

Estimate: about 1.5 to 2 hours in total.

## 2. Full app: one full box of 50

| Folder | What | Amount |
|---|---|---|
| `data/raw/box/` | Open box of one type: full, 1 to 5 missing, empty. Move the wires each time | At least 50 arrangements |
| `data/raw/caps/` | Each type moving on the belt, print up | 2 minutes per type |
| `data/raw/sticker/` | Closed box, sticker up: right, wrong and no sticker | 10 of each |

Count by hand before recording. For the box frames use two classes: `lid` and `empty_slot`. Label about 30 frames, train, run `scripts/prelabel.py` on the rest, correct them and train again. Keep at least 10 arrangements out of training.

Do not train on the "one missing" picture from the PDF. Its hole is drawn on.

## 3. Labels for the blur reader

`models/rating.pt` reads labels that are blurred by movement. It learned from 14 real labels in `samples/labels`. More real labels make it better, most of all from the real belt.

1. Take a sharp picture of a capacitor with the print up. Any size, any type.
2. Give it to Opus. It is cut to 960 x 510 with the word CAPACITORS at the same place as in the others, and saved as `samples/labels/<rating>_<name>.jpg`.
3. Train again, about one hour on the Mac:

```bash
python scripts/train_rating.py --weights models/rating.pt --steps 2500 --output models/rating_new.pt
```

Hold one label back (`--hold-back <name>`) to test on it. Replace the model only if the new one is better there.

## Still needed

- [ ] Phone test and chosen position
- [ ] 15 sample videos
- [ ] **One full box of 50 capacitors**
