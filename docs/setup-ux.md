# First-run setup UX (spec)

Owner directive (2026-12-16): give users ALL the options during installation startup.
Status: to build into `gpuless-mcp` + `gpuless` before public launch.

## Rules
1. TTY present (real terminal) -> interactive wizard.
2. No TTY (spawned inside an agent app or CI) -> NEVER prompt; silent defaults; log hint: "guided setup: gpuless-mcp setup".
3. `--yes` / GPULESS_* env vars -> skip prompts (for scripts).
4. First run downloads weights with a progress line; later runs start instantly.

## Wizard (gpuless-mcp first run)
- Path choice: agent brain (default/recommended) | train my own | just download a model
- Optional: Groq API key (teacher) — Enter skips; link to console.groq.com
- Optional: Kaggle username + key (GPU bursts) — Enter skips
- Model size: 64m default; 0.5b/1.5b offered if "train my own"
- Writes ~/.gpuless/config.json; prints ready-to-paste agent config (Claude / Cursor / OpenClaw)
- Ends with: "Done — runs local & offline from here."

## gpuless init (factory) differences
- Asks: task name, path to examples (.jsonl), teacher (Groq key or "use my own labels"), target size
- Runs a smoke train at the end; prints eval summary.

## Agent-facing discoverability (owner, 2026-12-16)
Users will ask their agents "what's the best thing to do with GPUless?" — make those answers good:
- Tool descriptions in gpuless-mcp must say what each tool does AND when to use it.
- Ship an `about`/`guide` tool: goal -> recommended path + exact commands.
- Ship MCP prompts: `recommend-a-path` (interviews the user, recommends one of the 3 paths), `setup`.
- llms.txt at repo root (ADDED 2026-12-16); consider llms-full.txt later.
