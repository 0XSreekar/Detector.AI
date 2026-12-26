# Start here

One phone above the belt does everything. No second camera.

## Step 1: install and sign in (Mac 1, once)

Needs Homebrew and Node.

```bash
brew install python@3.12 gh ffmpeg scrcpy
brew install --cask android-platform-tools antigravity-cli
npm install -g @openai/codex

gh auth login      # GitHub
agy                # Antigravity: sign in, then close it
codex login        # Codex: choose "Sign in with ChatGPT", never an API key
```

On the phone: Settings > About phone > Software information, tap **Build number** 7 times. In Developer options, turn on **USB debugging**. Connect the cable and tap **Allow**. Turn it off when the project is finished.

## Step 2: start the build

1. Unzip `qc-opus.zip` and open the `qc-opus` folder in Claude Code.
2. Type `/model opus`.
3. Paste everything in the box in `PROMPT.md`.

Opus starts Antigravity, Codex and Sonnet by itself.

## Step 3: choose the camera position (while it builds)

Put one capacitor under the phone, print up, in strong light. The phone is 75 cm above it.

```bash
scrcpy --video-source=camera --camera-facing=back --camera-size=3840x2160 --camera-zoom=3 --video-codec=h265 --video-bit-rate=40M --no-audio --time-limit=10 --record=test_75cm.mp4
```

Open the video, pause it and zoom in on the rating.

| Result | Use this position for everything |
|---|---|
| Rating is sharp | **A:** 75 cm, zoom 3 |
| Rating is blurry | **B:** about 28 cm, zoom 1. This is the setting now: BOSS chose 1x |

Fix the phone there and do not move it again. Training videos and live use must have the same height and the same zoom.

## Step 4: record, label, train (not needed now)

The app uses the trained model `models/lids.pt`. It is not in Git: copy it by AirDrop to another Mac. Without it the app looks for the round white tops and the 10 x 5 pattern. Record and train again only if the live count is too often Amber.

Follow `DATA.md`, part 1. Both people label, Mac 2 trains.

On Mac 2, after BOSS invites the teammate to the GitHub repo:

```bash
brew install python@3.12
git clone <address from Opus> qc-train
cd qc-train
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Step 5: show the counting sample

```bash
python scripts/demo_count.py --sample 5 --source <a video of the open box>
python scripts/demo_count.py --sample 5 --source phone
```

The first line plays a file. The second is live from the phone. In `~/Downloads/qc-opus` write `../qc-venv/bin/python` in place of `python`.

## Step 6: run the full app

```bash
cd ~/Downloads/qc-opus
PYTHONPATH=src ../qc-venv/bin/python -m capqc.main --source phone
```

Then open http://127.0.0.1:8000 in the browser. A video file works in place of `phone`. `Ctrl+C` stops the app.

The app opens in **Adjust**: nothing is checked and no alarm sounds. Lay one capacitor with its print up: the app finds it, zooms in and shows its rating and volts. With a few capacitors in an open box it counts the standing and the lying ones. **Stop detecting** switches all reading and counting off and leaves the picture. Move the phone, set the zoom (1x at the start), then press **Start checking**. **Adjust camera** brings you back. If capacitors were already read, that box can no longer be Green. A zoom set on the page is forgotten when the app stops; the lasting one is `capture.zoom` in `config/config.yaml`.

**Moving belt.** Capacitors and stickers are read while they move. Only the count needs the open box to stand still.

- Blur is the enemy. The phone about 30 cm above the belt and a strong lamp on it are worth more than any setting.
- Try the two camera options, alone and together, and keep what reads best:

```bash
PYTHONPATH=src ../qc-venv/bin/python -m capqc.main --source phone --fast
```

```bash
PYTHONPATH=src ../qc-venv/bin/python -m capqc.main --source phone --fast --light
```

`--fast` runs the camera at 4K with 120 pictures a second, so no picture is exposed longer than 1/120 s. The picture gets darker. `--light` switches the phone's light on. If the phone refuses one of them, the app says so in the terminal and goes on without both.

- The belt or cloth should fill the picture. A white floor at the edge is ignored.

**Put a dark cloth under everything.** On a brown table or floor the app can take the table for an open box.

If the count is Amber, "Move the wires": bend the wires away from the tops and hold the box still. Do not use a sample model that knows only `lid`: then no box can pass.

All 50 capacitors must pass the camera before the open box. With fewer, the screen turns Red and the Mac plays a warning sound three times. Keep the sound of the Mac on.

Hold the closed box with the sticker up for about 4 seconds. Reading takes about 3.

Avoid strong light spots on the open box. Keep loose capacitors off the belt beside the box. Leave a gap between capacitors, because two that touch cannot be read.

## If something stops

| Problem | Do this |
|---|---|
| Codex or Antigravity is out of quota | Tell Opus: `Codex is not available. Use a Claude builder agent for tasks/CODEX.md.` Do not buy credits |
| Antigravity writes no files | Open a terminal in `qc-antigravity`, run `agy` once and trust the folder. Then tell Opus to start it again |
| The phone is not found | Run `adb devices`. If it says `unauthorized`, tap **Allow** on the phone |

## On a Windows PC with a webcam

See [WINDOWS.md](WINDOWS.md).
