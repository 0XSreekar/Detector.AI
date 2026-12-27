# Task: Claude Opus (chancellor)

## Before the builders start

1. Create `src/capqc/contracts.py` and `config/config.yaml` exactly as written at the end of `INTERFACES.md`. They are then frozen.
2. Create `src/capqc/__init__.py`, all folders in the `AGENTS.md` table, `pytest.ini` (`pythonpath = src`, marker `phone`) and `config.py`.
3. Create `requirements.txt`: numpy, opencv-python, pyyaml, rapidocr, onnxruntime, openocr-python, ultralytics, fastapi, uvicorn, pytest, httpx.
4. Create `.gitignore`: `data/`, `models/`, `runs/`, `*.mp4`, `*.pt`, `*.onnx`, `__pycache__/`, `.venv/`.
5. Create one Python 3.12 environment outside the clones and install `requirements.txt`.
6. `rapidocr` also installs `opencv-python-headless`, which can break video windows. Remove it and repair OpenCV:
   ```bash
   pip uninstall -y opencv-python-headless
   pip install --force-reinstall --no-deps opencv-python
   ```
7. Load the RapidOCR and OpenOCR models once, so they are downloaded. Codex has no network in its sandbox.
8. Check that every photo in `samples/README.md` is there.
9. Create the GitHub repo, push, make the clones and start the builders as described in `PROMPT.md`. Tell both builders which Python to use.

## Build

- `config.py`: loads and checks `config.yaml`.
- `scene.py`: what is in view: nothing, capacitor, open box or closed box. It changes only after `settle_frames` equal frames. The box is white with red and purple print outside and brown inside.
- `session.py`: `BoxSession`, with the rules below.
- `main.py`: joins capture, scene, readers, session and web.

## Session rules

1. The first clear rating sets the type for the run.
2. A different rating in the same run makes the run Red: "Wrong type".
3. An Amber capacitor does not set or change the type. The box can then not be better than Amber.
4. The verdict comes when the count and the sticker are both in. Any Red gives Red, all Green gives Green, otherwise Amber.
5. Fewer than 50 capacitors read before the box: Red, "Only 49 of 50 capacitors were read", with a sound when the open box arrives. Chosen by BOSS. An unclear capacitor counts as read here, because rule 3 already makes it Amber.
6. **No sticker: Red.**
7. After the verdict the next capacitor starts a new run.

## After the builders finish

1. Send each module to Sonnet, and each failure back to its owner with the exact case.
2. Join the parts and run `tests/integration`.
3. Write `status/OPUS.md`: what works, what does not, what was not tested.
