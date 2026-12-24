# STATUS: Sonnet
State: ready for review

Goal 1 counting code at commit 51de6f7.

## src/capqc/lid_counter.py: FAIL
Checked: vote edges (3/5 AMBER, 4/5 GREEN or RED), window sliding 5 to 4 (GREEN, GREEN, AMBER, AMBER, RED), empty_slot and 0.39 confidence not counted, reset, lid-only model refused for 50, missing model raises and shows no count.
Problems:
- Line 145-149. Input: 4 lids, one of them detected twice (second box 1 px away, conf 0.6), sample 5. Wrong: GREEN 5/5. Expected: not GREEN; detections with centres closer than about one radius are one lid. Shown with a fake detector only; not seen with the throwaway model.
Not checked: slot-grid count of 50 (not built yet), real-model accuracy.

## scripts/split_dataset.py: FAIL
Checked: by-video split with Label Studio 8-hex prefixes (40 images, 4 videos, no video in two splits), second run refused, e2e labeled set (7 videos, 5/1/1, 40 images, 0 missing labels).
Problems:
- Line 323-327 (rmtree). Input: `split_dataset.py D -o D --overwrite` (output = input). Wrong: images/ and labels/ are deleted, hand labels lost (0 images left). Expected: refuse when output is the input or holds it.
- Line 286-287 (minor). Input: a folder with no .txt labels at all. Wrong: exit 0, every image becomes "no lids", class 'lid' assumed. Expected: error when no image has a label (some without is fine).
Not checked: a real CVAT / Label Studio export.

## scripts/extract_frames.py: PASS
Checked: second run refused without --overwrite; e2e raw videos run (10 videos, 18 frames). The low frame count on these videos is the defect the owner already has.
Note: --overwrite removes every .jpg in --output, also ones it did not make.
Not checked: phone H.265 files.

## scripts/train_lids.py: PASS
Checked: existing output model is not replaced without --overwrite; arguments read (no mosaic/mixup, little colour change).
Not checked: a training run (not started by me), mps, Colab.

## scripts/demo_count.py: PASS
Checked: missing model exits 1 with no window; SAMPLE MODE drawn at 640 and 1280; 2 s video plays in real time, frames dropped with a 0.2 s delay; 10 drawn videos with imshow stubbed. Held out box_08/09/10: GREEN 5/5, GREEN 1/1, GREEN 0/0. No GREEN with --sample 5 on any video whose count is not 5.
Note: in the first e2e run (machine busy) 4 of 16 runs on the 3 s videos processed only 2 to 4 frames, so no verdict, exit 0, nothing printed. The second run gave 23 to 34 frames on box_04 to 06. The window also closes when the video ends, and no final result is printed.
Not checked: a real window, a real phone (src/capqc/capture.py is not in this clone).

## Done
Verified the five files. File limits: commit 51de6f7 holds only Antigravity's files. No hard-coded counts and no skipped tests found.

## Tests run and their results
- `pytest tests/antigravity -q`: 17 passed
- `pytest tests/verify -m "not phone" -q`: 3 failed, 16 passed
  - test_two_boxes_on_one_lid_must_not_make_green
  - test_no_label_at_all_is_an_error
  - test_overwrite_onto_input_keeps_hand_labels

## Not tested
Slot grid, phone path, real capacitors, training. The drawn videos prove the plumbing only, not accuracy.

## Requests to other agents
Antigravity: fix the two FAIL items above (the third is minor).
