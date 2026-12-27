# Task: Antigravity (builder)

Read `AGENTS.md`, `PROJECT.md`, `INTERFACES.md` and `src/capqc/contracts.py`. Change only the files you own. Opus runs your tests, commits and pushes for you.

## Order

**Goal 1, the counting sample with 5 capacitors:**

1. `scripts/extract_frames.py`, `split_dataset.py`, `train_lids.py`. Finish these first, because BOSS needs them to train.
2. `lid_counter.py`: finding lids and voting
3. `scripts/demo_count.py` with sample mode

**Goal 2:** `slot_grid.py`, the slot rules in `lid_counter.py`, `prelabel.py`, `evaluate_lids.py`, then `web/`.

## 1. `scripts/`

| Script | What it does |
|---|---|
| `extract_frames.py` | Takes sharp, different frames from videos |
| `split_dataset.py` | Splits by **video**, never by frame, into train, val and test |
| `train_lids.py` | Trains YOLO26s (`yolo26s.pt`) at 1280 pixels on `mps`, or CUDA on Colab. Copies the best model to `models/lids.pt` |
| `demo_count.py` | The live sample, see below |
| `prelabel.py` | A first model labels new frames for a person to correct |
| `evaluate_lids.py` | Boxes counted right, wrong and Amber, not only mAP |

Each has `--help` and does not overwrite data without a flag. No strong colour changes and no artificial holes in the training data.

**`demo_count.py`**

- `--source <video>` uses OpenCV. `--source phone` uses `capqc.capture`.
- `--sample 5` counts lids without the slot grid and compares with that number. The words **SAMPLE MODE** stay on the screen.
- Shows the live picture, a circle on each lid and a large `4 / 5`. Green: the count matches. Red: it does not. Amber: frames disagree.
- Plays a video at its real speed and drops frames if the model is slower.
- It may open a window, because it is not inside `src/`.

## 2. `lid_counter.py`

`LidCounter(cfg)` with `update`, `overlays` and `reset`. Allow the detector to be passed in, so tests need no trained model.

1. Classes: `lid` and `empty_slot`. The first sample model has only `lid`. That is enough for sample mode, but the 50-capacitor count must refuse it with a clear message.
2. No model file: raise `ModelMissing`. Never invent a count.
3. Vote per slot, `agree` out of `frames`.

| Case | Result |
|---|---|
| 50 filled, none extra | `GREEN` |
| One or more holes **seen** | `RED`, "Expected 50, Found 48" |
| Lids that fit no slot | `RED`, with the count |
| A hidden slot and no hole seen | `AMBER`, "Move the wires" |

## 3. `slot_grid.py`

Pure geometry. Fit a 10 x 5 grid to the lids and holes. The box may be turned, seen at a slight angle, and have uneven rows. Match each point to one slot, within about half a slot. Return filled, empty and hidden slots, and lids that fit no slot. With too few points, say so and do not guess.

## 4. `web/`

`create_app(state) -> FastAPI`, routes in `INTERFACES.md`. One page, plain HTML, CSS and JavaScript, no build step, no outside links.

- Live video on the left.
- One very large result on the right: green tick, red cross or amber question mark, with the word and the reason.
- Below it: capacitor, count (`49 / 50`) and sticker.
- The last capacitor's brand, rating, voltage, tolerance and date.
- Finished boxes, newest first.
- A clear message when the phone stops or the counting model is missing.
- Readable from 3 metres.

## Tests in `tests/antigravity/`

- Sample mode: 5 lids `GREEN`, 4 lids `RED`, changing frames `AMBER`.
- Full grid: 50 and `GREEN`. One to five seen holes: `RED` with the right slots.
- One hidden slot: `AMBER`, never `GREEN` or `RED`. 51 lids: `RED`.
- The grid works at any angle, with uneven rows and slight perspective.
- No model file raises `ModelMissing`.
- Every web route answers, with and without a video frame.
