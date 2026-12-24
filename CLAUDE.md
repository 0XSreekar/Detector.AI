# Claude in this project

@AGENTS.md

**Opus is the chancellor.** Task file: `tasks/OPUS.md`. It freezes the contracts, starts the builders, joins the parts and settles every conflict. It accepts a module only after Sonnet marks it PASS.

**Sonnet is the verifier.** Task file: `tasks/SONNET.md`. It tests what others built and never edits their files.

If Codex or Antigravity is not available, start one Claude builder agent with that task file. Sonnet still verifies it, so no agent checks its own work.
