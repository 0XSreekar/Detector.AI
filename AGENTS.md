# Rules for every agent

Read this file, `PROJECT.md`, `INTERFACES.md` and your own file in `tasks/`. Then start.

## Roles

| Agent | Role |
|---|---|
| **Claude Opus** | Chancellor. Design, joining, final decisions |
| **Antigravity** | Builder. Counting, training scripts, screen |
| **Codex** (GPT-6.3 Astra, in the ChatGPT app) | Builder. Phone video, reading, sticker, finding lids without training |
| **Claude Sonnet** | Verifier. Tests everything, builds nothing |

## Files you may change

| Agent | Files |
|---|---|
| Opus | `*.md` in the root, `tasks/`, `config/`, `samples/`, `.gitignore`, `requirements.txt`, `*.bat`, `.gitattributes`, `pytest.ini`, `tests/integration/`, `status/OPUS.md`, and in `src/capqc/`: `__init__.py`, `contracts.py`, `config.py`, `scene.py`, `session.py`, `trained_lids.py`, `close_up.py`, `loose_count.py`, `rating_net.py`, `main.py`, and `scripts/rating_pictures.py`, `scripts/train_rating.py` |
| Codex | `tests/codex/`, `status/CODEX.md`, and in `src/capqc/`: `capture.py`, `ocr_engine.py`, `rating_parser.py`, `capacitor_reader.py`, `sticker_reader.py`, `circle_lids.py`, `lying.py` |
| Antigravity | `scripts/` (but `rating_pictures.py` and `train_rating.py` are Opus's), `tests/antigravity/`, `status/ANTIGRAVITY.md`, and in `src/capqc/`: `lid_counter.py`, `slot_grid.py`, `web/` |
| Sonnet | `tests/verify/`, `status/SONNET.md` |

1. Never edit a file you do not own. Write the request in your status file.
2. `contracts.py` and `config.yaml` are frozen. Only Opus changes them.
3. A new package is a request to Opus.
4. If an agent is replaced by a Claude builder agent, the replacement follows the same task file and the same limits.

## Git

1. Each agent has its own clone: `qc-opus`, `qc-antigravity`, `qc-codex`, `qc-sonnet`. `qc-train` on Mac 2 is for people.
2. Everyone uses `main`. No file has two owners, so there should be no conflicts. A conflict means someone broke the table above: stop and tell Opus.
3. **Opus commits and pushes for Antigravity and Codex.**
4. Run `git pull --rebase` before a push. Add files by name, never `git add .`. Never force-push.
5. Videos, datasets and trained models stay out of Git. Send them by AirDrop.

## How to work

1. Goal 1, the counting sample, comes first.
2. Follow the requirements. Do not add features or swap a chosen tool.
3. Do not spend more than 5 minutes re-checking something already verified.
4. Do not repeat a passed test unless its code changed.
5. Do not ask BOSS to confirm each step. Write an essential question in your status file and carry on.

## Honesty

1. **Never fake a result.** No hard-coded counts or ratings, no skipped test reported as passed.
2. A missing model, phone or file gives a clear error, never a made-up answer.
3. When in doubt return `AMBER`, never `GREEN`.
4. Report only what you measured, on what, and how many. Say what was not tested.

## Safety

- No passwords, tokens or personal data in Git.
- Free tools only. No credits, no API keys, no trials that need a card.
- Do not turn off security settings, permissions or sandboxes.

## Code

- Python 3.12. Images are BGR `uint8`.
- Import shared types from `capqc.contracts`. Read settings through `capqc.config`.
- No windows and no `input()` inside `src/`.
- Use `pathlib`. Paths may contain spaces.

## When you finish

Write your status file with these parts, then stop:

```
# STATUS: <agent>
State: working | ready for review | blocked
## Done
## Tests run and their results
## Not tested
## Requests to other agents
```
