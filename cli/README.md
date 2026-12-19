# gpuless — CLI

One command to **train, route, and serve** small task-specific AI models on ordinary
CPUs. No GPU. No cloud accounts. Everything local.

Part of **[GPUless](https://github.com/Landon87/GPUless)**.

## Install

```bash
pip install gpuless                 # CLI (pulls gpuless-mcp)
pip install "gpuless[route]"        # + local model inference (CPU torch)
```

## Thirty seconds

```bash
gpuless setup                       # guided first run — picks your path
gpuless route "remind me to call mom at 6"
# -> reminder  {"what": "call mom", "when": "6pm"}
```

## Commands

| command | what it does |
|---|---|
| `gpuless setup` | guided first run (path choice, optional keys, agent config printed) |
| `gpuless doctor` | CPU / RAM / torch / model checks for this machine |
| `gpuless route "msg"` | map a message to tool calls (`--json` for machines) |
| `gpuless models` | list local models + training runs |
| `gpuless pull` | download the 64M Bouncer model (~137 MB, once) |
| `gpuless train --data ex.jsonl` | train on your own examples — **auto-fits batch/length to your free RAM** |
| `gpuless runs [id]` | list runs, or inspect one (status + log tail) |
| `gpuless serve` | local HTTP: `/health`, `/route`, `/v1/chat/completions` |

## Serve example

```bash
gpuless serve --port 8020
curl -s localhost:8020/route -d '{"message":"buy 50 bucks of SOL"}'
# {"calls":[{"t":"trade_execute","a":{"action":"buy","amount_usd":50}}], ...}
```

Point any OpenAI-compatible client at `http://127.0.0.1:8020/v1` — the "model"
(tool routing) answers in the standard chat-completions shape.

## Relationship to gpuless-mcp

- **`gpuless-mcp`** plugs the same engine into agents (Claude Desktop, Cursor, OpenClaw).
- **`gpuless`** (this) is the hands-on CLI for humans: setup, train, serve, inspect.

Both share one implementation (`gpuless_mcp` modules) and one model cache (`~/.gpuless/`).

License: MIT.
