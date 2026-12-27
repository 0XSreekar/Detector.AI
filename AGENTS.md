# Rules for AI agents

- Read `README.md` and `docs/interfaces.md` first. Python 3.12, images are BGR `uint8`.
- Never fake a result, a count or a test. When in doubt the app returns `AMBER`, never `GREEN`.
- Report only what you measured, on what, and how many. Say what was not tested.
- Shared types come from `capqc.contracts`, settings from `capqc.config`. No windows and no `input()` in `backend/`.
- Paths can contain spaces.
- Models, videos and datasets stay out of Git. So do passwords, tokens and personal data.
- Free tools only: no credits, no API keys. Do not turn off security settings, permissions or sandboxes.
- `git pull --rebase` before a push. Add files by name. Never force-push.
