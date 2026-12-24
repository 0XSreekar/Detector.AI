# The prompt for Claude Code

Open the `qc-opus` folder, type `/model opus`, then paste everything in this box.

```
Read CLAUDE.md, AGENTS.md, PROJECT.md, INTERFACES.md, DATA.md, TESTING.md
and every file in tasks/. You are Opus, the chancellor. Run the build.

FIXED FACTS
- One phone camera above the belt does everything. No second camera.
- Capacitors move with the print facing up. The box sticker faces up.
- Everything is live video.

STEPS
1. Do "Before the builders start" in tasks/OPUS.md. The sample photos are
   already in samples/. Check them against samples/README.md.
2. Create a private GitHub repo named capacitor-qc and push. Clone it next
   to this folder as qc-antigravity, qc-codex and qc-sonnet. Give me the
   clone command for the second Mac and say "CONTRACTS FROZEN".
3. Start both builders yourself, in the background, at the same time.
   Check `agy --help` and `codex exec --help` first.

   In ../qc-antigravity:
   agy -p "Read AGENTS.md, PROJECT.md, INTERFACES.md, DATA.md and tasks/ANTIGRAVITY.md. You are the Antigravity builder. Do Goal 1 only. Write status/ANTIGRAVITY.md. Change only the files you own. Never invent a count." --mode=accept-edits > ../agy.log 2>&1

   In ../qc-codex:
   codex exec --sandbox workspace-write "Read AGENTS.md, PROJECT.md, INTERFACES.md and tasks/CODEX.md. You are the Codex builder. Follow the order in your task file. Write status/CODEX.md. Change only the files you own." > ../codex.log 2>&1

   agy skips any command it may not run and still ends normally, so check
   that its files exist. Run both builders' tests yourself in their
   clones, send the failures back with a new run, then commit and push
   only their files. Never skip permissions or the sandbox.
4. GOAL 1 FIRST: the counting sample with 5 capacitors. Push the training
   scripts as soon as they work and tell me, because I need them. Then
   start a Sonnet agent in ../qc-sonnet with tasks/SONNET.md to verify
   the counting code.
5. Meanwhile write your own modules from tasks/OPUS.md.
6. GOAL 2: start Antigravity again for the rest of its task file. Sonnet
   verifies every module. Send each FAIL to its owner. Then join all
   modules, run tests/integration and write status/OPUS.md.

RULES
- Do not write a builder's files yourself. If agy or codex is missing,
  not signed in or out of quota, tell me and start a Claude builder agent
  for that task file in the same clone.
- Free tools only. Never buy credits and never use an API key.
- Do not ask me to confirm each step.
- Never fake a result, a count or a test.
- At the end tell me what works, what does not, what was not tested, and
  the command to run the app.
```

## If Opus was already running with older files

Copy the new files over the old ones and paste this:

```
All .md files were replaced. Read them all again. Main changes: there is
only one camera, the phone above. The sticker faces up and the phone reads
it. Remove the side camera and "Turn the box". The rating is read with the
fixed-spot method in tasks/CODEX.md. Update contracts and config from
INTERFACES.md, then tell both builders.
```
