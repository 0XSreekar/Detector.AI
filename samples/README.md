# Samples

Photos taken by hand. None is from a moving belt or from the final camera position. The counting model was trained on edited copies of `box_full_50.jpg` and `box_open_5.jpg`, so a good count on these two proves little. The belt, sticker and closed-box photos were used as pictures without lids.

| File | True value |
|---|---|
| `belt_2.00.jpg` | 2.00 MFD, a second capacitor partly in view |
| `belt_2.25.jpg` | 2.25 MFD |
| `belt_2.50.jpg` | 2.50 MFD |
| `belt_3.15.jpg` | 3.15 MFD, two others partly in view |
| `belt_4.00.jpg` | 4.00 MFD, blue wires |
| `cap_2.00_a.jpg` | 2.00 MFD, in a hand |
| `cap_2.50_a.jpg` | 2.50 MFD, in a hand, print horizontal |
| `cap_2.50_b.jpg` | 2.50 MFD, in a hand, glare beside the rating |
| `cap_3.15_a.jpg` | 3.15 MFD, in a hand |
| `cap_4.00_a.jpg` | 4.00 MFD, in a hand |
| `cap_blank_side.jpg` | No rating visible. Must not be Green |
| `cap_base.jpg` | Base with raised logo. No rating |
| `cap_wire_end.jpg` | Wire end. No rating |
| `sticker_2.50_qty50.jpg` | Sticker: 2.50 MFD, QTY 50 No's |
| `box_qr_end.jpg` | Box end with a QR code. No sticker |
| `box_long_side_a.jpg` | Long side. No sticker |
| `box_long_side_b.jpg` | Long side. No sticker |
| `box_open_5.jpg` | Open box, 5 capacitors, one of each type |
| `box_1_lying_blank.jpg`, `box_1_lying_print.jpg` | Cut from the live phone view: 4 standing, 1 lying (blank side or print up) |
| `box_on_cloth.jpg` | Live phone view, right part cut off: 4 standing, 1 lying 2.25 MFD |
| `cloth_with_flowers.jpg` | The same view with the box painted out. No capacitor |
| `labels/` | 14 real capacitors, upright, 960 x 510, cut so that the word CAPACITORS is always at the same place. For `scripts/train_rating.py`. Name = rating |
| `box_closed_on_wood.jpg` | Live phone view, right part cut off: closed box not whole in view, 2.25 MFD capacitor beside it, brown table |
| `box_open_9_on_wood.jpg` | The same table: open box, 9 standing |
| `box_1_lying_close.jpg` | Open box larger than the picture: 1 lying 2.25 MFD, the others cut off |
| `box_7_standing_2_lying.jpg` | Live phone view, cut: 7 standing, 2 lying (one with print, one blank) |
| `box_full_50.jpg` | Factory box, 50 capacitors, 10 rows of 5 |
