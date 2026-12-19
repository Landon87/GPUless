# gpuless-mcp

MCP server for **[GPUless](https://github.com/Landon87/GPUless)** — run and train small AI
models on ordinary CPUs. No GPU. No cloud account. No per-call bills.

## Install

```bash
# from the repo (works today)
pip install "gpuless-mcp @ git+https://github.com/Landon87/GPUless.git#subdirectory=mcp"
# or with uv
uvx --from "git+https://github.com/Landon87/GPUless.git#subdirectory=mcp" gpuless-mcp

# PyPI — coming soon (pending account):  pip install gpuless-mcp
```

For `gpuless_route` (local model inference) you also need CPU torch:

```bash
pip install "gpuless-mcp[route] @ git+https://github.com/Landon87/GPUless.git#subdirectory=mcp"
```

## Wire it into your agent

Any MCP client (Claude Desktop, OpenClaw, Cursor, ...):

```json
{
  "mcpServers": {
    "gpuless": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Landon87/GPUless.git#subdirectory=mcp", "gpuless-mcp"]
    }
  }
}
```

## Tools

| tool | what it does |
|---|---|
| `gpuless_route` | maps a short message to executable tool calls with the local 64M **Bouncer** model (CPU, ~0.7s/msg warm) |
| `gpuless_train` | starts a narrow-task training run on this machine — runs land in `~/.gpuless/runs/<id>/` |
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
