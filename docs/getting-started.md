# Getting started on a Mac

For Windows see [windows.md](windows.md). Run all commands in the project folder.

## Install once

```bash
brew install uv ffmpeg scrcpy && brew install --cask android-platform-tools
```

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Copy the trained models into `models/` (see [models/README.md](../models/README.md)).

On the Android phone, turn on **USB debugging** in the Developer options, connect the cable and tap **Allow**. Turn it off again when the project is over.

## Start

Double-click `mac/START.command`. The page http://127.0.0.1:8000 opens by itself. `Ctrl+C` stops the app. Other sources:

| Source | Command |
|---|---|
| Phone, 120 pictures a second for moving items | `mac/START.command --source phone --fast` |
| The same with the phone's light on | `mac/START.command --source phone --fast --light` |
| Webcam | `mac/START.command --source webcam` |
| A video or picture file | `mac/START.command --source samples/box_full_50.jpg` |

`--fast`, `--light` and a real webcam on the Mac are not tested yet.

## Use

1. The app opens in **Adjust**: nothing is checked and no alarm sounds. Point the camera straight down, about 30 cm above the belt. Close the phone's own Camera app.
2. Only the belt or table may be in view, no floor and no shoes. Use strong, soft light.
3. Press **Start checking**.
4. Capacitors pass one after another, print up, with a gap between them.
5. Show the open box and hold it still. Bend wires away from the tops.
6. Show the closed box with the sticker up for about 4 seconds.

Fewer than 50 capacitors read before a box gives Red and three warning sounds.

## Count only

```bash
.venv/bin/python scripts/demo_count.py --sample 5 --source phone
```

## If something stops

| Problem | Do this |
|---|---|
| The phone is not found | Run `adb devices`. If it says `unauthorized`, tap **Allow** on the phone |
| "The phone did not start its camera" | Close the phone's own Camera app |
| Labels stay Amber | More light, camera nearer, slower belt |

## Tests

```bash
.venv/bin/python -m pytest -m "not phone"
```
