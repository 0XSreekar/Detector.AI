# Capacitor QC

![Capacitor QC](docs/images/hero.jpg)

One phone camera above a belt checks every box of capacitors, live: it **reads** each capacitor, **counts** the 50 in the open box, **reads the sticker** on the closed box, and shows Green, Red or Amber.

![The operator's screen: 5 of 50 capacitors in the box, so the result is Red](docs/images/screen.jpg)

| Check | How |
|---|---|
| 1. Read each capacitor | PP-OCRv6 text reader, plus our own network for blurred, moving labels. Many pictures must agree |
| 2. Count the open box | YOLO26 trained on our boxes, matched to the 10 x 5 pattern of a full box |
| 3. Read the sticker | Rating and quantity must match checks 1 and 2 |

Green needs all three. One wrong part makes the box Red. If a print is not clear, the result is Amber and a person checks it.

![50 of 50 capacitors found under loose wires](docs/images/count.jpg)

## Start

| Computer | Guide | Then |
|---|---|---|
| Mac with an Android phone | [docs/getting-started.md](docs/getting-started.md) | `mac/START.command` |
| Windows with a webcam | [docs/windows.md](docs/windows.md) | `windows\START.bat` |

The page opens at http://127.0.0.1:8000. Everything runs on the computer itself. The trained models are not in Git: see [models/README.md](models/README.md).

## Folders

| Folder | What is in it |
|---|---|
| `frontend/` | The operator's page: HTML, CSS and JavaScript |
| `backend/capqc/` | The app: camera, readers, counter, decisions and web server |
| `config/` | All settings in one file |
| `models/` | Trained models (not in Git) |
| `samples/` | Real photos for the tests |
| `scripts/` | Training, labelling and the counting demo |
| `tests/` | `reading`, `counting`, `integration`, `verify` |
| `docs/` | Guides, and how the app was built |
| `mac/`, `windows/` | Start files |
| `videos/`, `data/` | Recordings and training material (not in Git) |

## How a picture moves through the backend

```
capture.py          phone, webcam or file
  scene.py          empty belt, capacitor, open box or closed box?
    capacitor_reader.py + rating_net.py    rating on the capacitor
    lid_counter.py + trained_lids.py       capacitors in the box
    sticker_reader.py                      rating and quantity on the sticker
  session.py        compares all three: Green, Red or Amber
web.py              sends the result to the page in frontend/
```

## What was measured

| Test | Result |
|---|---|
| Live with the phone, not moving: 5 capacitors in a box, one label | All 5 counted, label right |
| Live with the phone: box sticker, one capacitor on a table | 2.50 MFD and 50 read, 2.25 MFD read |
| Simulated belt: 360 blurred labels the network had never seen | 281 right, 79 Amber, 0 wrong |
| Full boxes with other wire colours, drawn on one real photo | 107 of 112 exact |

![Reading labels on a simulated belt](docs/images/moving.jpg)

## Known limits

- Not tested yet: a real moving belt, a real full box in front of the camera, a complete Green box.
- **It can still be wrong in some cases:** a digit with its middle washed out, a light bar across a sticker digit, a hidden outer row, or a plain white disc with wires in an empty place. Nine tests in `tests/verify` show these and fail on purpose until they are solved.
- The camera must see only the belt or table, in strong, soft light.

Built with Python, PyTorch, Ultralytics YOLO26, RapidOCR, OpenOCR, OpenCV and FastAPI.
