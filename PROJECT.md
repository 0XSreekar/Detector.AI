# Capacitor QC: project plan

One app and one phone camera, live. It reads each capacitor on the belt, counts the capacitors in the open box, reads the box sticker, and shows Green, Red or Amber.

- **Owner:** BOSS
- **Deadline:** Saturday, 26 December 2026
- **Budget:** zero. Free tools only

## 1. What it must do

| Check | Green | Red | Amber (not sure) |
|---|---|---|---|
| **1. Capacitor on the belt** | Rating read, same type as the rest of this run | A different type, or a rating we do not make | Print unclear, hidden, or decimal point unclear |
| **2. Open box** | 50 / 50 | Empty slot seen, or extra capacitors | A slot is hidden, for example by wires |
| **3. Box sticker** | Rating and quantity match checks 1 and 2 | Wrong rating, wrong quantity, unreadable sticker, or **no sticker** | Frames disagree |

**The box passes only when all three are Green.** Any Red makes the box Red. Otherwise it is Amber.

Fixed facts:

- One phone above the belt. **No second camera.**
- The belt never stops for reading: capacitors and stickers are read while they move. Only the count needs the open box to stand still (BOSS, 25 Dec).
- Capacitors move one after another with the print facing up. They can be anywhere in the picture and at any angle.
- The box sticker faces up.
- One box holds one type, 50 capacitors, one layer, 10 rows of 5. The next box may be another type.
- Everything is live. No buttons during a run. BOSS adjusts the camera first, then presses Start.
- A doubtful result is never shown as Green.
- The screen shows the brand, rating, voltage, tolerance and date. Only the rating decides.

## 2. The five types

| Rating as printed | Wires seen |
|---|---|
| 2.00 MFD | White |
| 2.25 MFD | White |
| 2.50 MFD | White here, yellow and black in the factory photo |
| 3.15 MFD | White |
| 4.00 MFD | Blue |

All are white AMCAP cylinders with the same print layout. The sticker gives the 2.50 MFD size as 28 x 52 mm. Wire colour does not identify a type. The lids carry no rating, so the type can only be read on the belt.

The real sticker says `2.50 MFD` and `QTY: 50 No's`.

## 3. Hardware

| Item | Choice |
|---|---|
| Camera | Samsung Galaxy S25 FE, flat above the belt, 4K, over USB with scrcpy |
| Position A | 75 cm above the lids, zoom 3 |
| Position B, if A is blurry | About 28 cm above the lids, zoom 1 |
| Mac 1 | MacBook Air M5, 16 GB. Runs the agents and the app |
| Mac 2 | Labelling and training |
| Light | Strong and soft, one lamp on each side |
| Belt | Dark and matt, slow. The dark blue cloth in the photos is good |

In both positions a 52 mm capacitor should be about 490 pixels long. This is calculated. **The phone test in `START.md` step 3 decides, and it has not been done yet.** Use one position for everything.

**Blur:** in our test the rating stayed readable up to about 4 pixels of blur. At 0.2 m/s that needs about 1/500 s exposure. scrcpy has no shutter setting, so use strong light and a slow belt.

## 4. How a frame moves through the app

```
S25 FE -> scrcpy -> capture.py      newest frame only, never a backlog
                 -> scene.py        nothing, capacitor, open box or closed box
                      capacitor  -> capacitor_reader.py -> CapacitorRead
                      open box   -> lid_counter.py      -> CountResult
                      closed box -> sticker_reader.py   -> LabelRead
                 -> session.py      joins the three results, decides the verdict
                 -> web/            live video, tick or cross, reason, log
```

All capacitors read since the last finished box belong to the next box. A different type in that run makes it Red: "Wrong type".

**Target time:** a result within 1 second after a capacitor is fully in view.

## 5. Models and tools (settled)

| Job | For Saturday | Later |
|---|---|---|
| Find a capacitor | OpenCV, white body on a dark belt | YOLO26n-OBB |
| Read the rating | PP-OCRv6 through RapidOCR, fixed-spot method in `tasks/CODEX.md` | Same |
| Backup reader | SVTRv2 through OpenOCR, ready-made weights | Trained on our faded prints |
| Find lids and empty slots | YOLO26s trained on drawn boxes and edited copies of our 2 open-box photos | OpenCV, round white tops in the 10 x 5 pattern, used when `models/lids.pt` is missing |
| Decide the count | Match lids to the 10 x 5 slots | Same |
| Read the sticker | PP-OCRv6 on the closed box, all four directions | Same |

YOLO26 is AGPL-3.0. It is free, but if this app is given to others its code must be open source too, or a paid licence is needed. A private repo is fine while building.

## 6. Reading rules

1. A rating is one or two digits, a dot, two digits, then MFD, µF or uF. Example: `2.50 MFD`.
2. **Never add a missing dot.** `250 MFD` goes to the backup reader. Still unclear means Amber.
3. Ignore all other numbers: 440, 5%, 2993, 25/85/21, 01.2027, CM/L.
4. A result needs 4 matching frames out of 5.
5. A rating that is not one of the five types is Red.
6. The closest pair is 2.00 and 2.50. Test it the most.

## 7. Counting rules

1. The model finds `lid` and `empty_slot`.
2. The 10 x 5 grid is fitted to the box in view, because real rows are not perfectly straight.
3. A slot is empty only when the hole is **seen**. No lid and no hole means hidden, which is Amber.
4. An upside-down capacitor still counts.
5. Without `models/lids.pt` the OpenCV counter is used. What is not clearly a top or a hole is hidden, which is Amber. The app never invents a count.

## 8. Goals

| Goal | What | Needs |
|---|---|---|
| **1. Counting sample** | Counts the 5 capacitors BOSS has, live, in SAMPLE MODE | 15 short videos |
| **2. Full app** | All three checks with 50 per box | One full box of 50 |

| Day | BOSS and teammate | Agents |
|---|---|---|
| Thursday | Phone test, 15 videos, 60 labels, show the sample | Contracts, counting code, live phone video |
| Friday | Full box: at least 50 arrangements, correct the labels | Reading, sticker, screen, joining, second training |
| Saturday | 30 new arrangements, final demo | Fix what fails |

## 9. What was measured

Measured on BOSS's own photos before writing this plan. The photos were taken by hand, and movement was simulated. **Nothing has been measured on a real belt.**

| Check | Result |
|---|---|
| Finding the capacitor with the config values | 5 of 5 photos |
| Normal text reading of the whole capacitor | **Missed 2.00 and 4.00 every time** |
| Fixed-spot reading, 5 types at 4 sizes | 20 of 20 right |
| 240 simulated moving frames, 0 to 8 pixels of blur | 179 right, 61 not sure, **0 wrong** |
| One fixed-spot read | About 0.03 s on a 2-core cloud computer |
| Sticker, 640 to 2576 pixels wide | Rating and quantity right every time |

## 10. Known limits

- The phone sees one place at a time. Capacitors, open box and sticker pass one after another.
- A wrong capacitor put straight into the box is not caught, because the lids show no rating.
- The sample with 5 capacitors does not prove that 50 can be counted.
- Real accuracy is unknown until it is measured on the belt.
