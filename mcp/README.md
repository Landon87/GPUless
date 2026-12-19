# gpuless-mcp

<!-- MCP registry ownership marker — the publisher reads this from the PyPI README. Do not remove. -->
mcp-name: io.github.landon87/gpuless

MCP server for **[GPUless](https://github.com/Landon87/GPUless)** — run and train small AI
models on ordinary CPUs. No GPU. No cloud account. No per-call bills.

## Install

```bash
pip install gpuless-mcp              # from PyPI
pip install "gpuless-mcp[route]"     # + local model inference (CPU torch)
```

Or straight from the repo:

```bash
pip install "gpuless-mcp @ git+https://github.com/Landon87/GPUless.git#subdirectory=mcp"
uvx --from "git+https://github.com/Landon87/GPUless.git#subdirectory=mcp" gpuless-mcp
```

## Wire it into your agent

Any MCP client (Claude Desktop, OpenClaw, Cursor, ...):

```json
{
  "mcpServers": {
    "gpuless": {
      "command": "uvx",
      "args": ["gpuless-mcp"]
    }
  }
}
```

Want local model inference too? Use `uvx --from "gpuless-mcp[route]" gpuless-mcp`
(that pulls CPU torch on first run, ~200MB).

## Tools

| tool | what it does |
|---|---|
| `gpuless_route` | maps a short message to executable tool calls with the local 64M **Bouncer** model (CPU, ~0.7s/msg warm) |
| `gpuless_train` | starts a narrow-task training run on this machine (auto-fits batch/length to free RAM) — runs land in `~/.gpuless/runs/<id>/` |
| `gpuless_status` | machine (CPU/RAM/GPU) + local models + training runs (+ one run's log tail) |
| `gpuless_models` | list local model weights and run outputs with sizes |
| `gpuless_guide` | what GPUless is and how to use it |

First `gpuless_route` call downloads the model (~137MB) from
[Hugging Face](https://huggingface.co/LandonDepaul/bouncer-64m) into
`~/.gpuless/models/bouncer-64m` — then it runs fully offline.

## Layout

```
~/.gpuless/
  models/bouncer-64m/   downloaded weights + tokenizer + code + prompt config
  runs/<id>/            train.json, train.log, and trainer outputs per run
```

Licensing: Apache-2.0. Base model lineage: MiniMind (Apache-2.0); some upstream
training-data components are CC-BY-NC — review before commercial deployment.
