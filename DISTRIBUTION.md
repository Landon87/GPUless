# Distribution — where GPUless is listed, and what still needs doing

Last updated: 2026-12-19

The rule for this file: every entry says what is **live**, what is **prepared**, or what is
**blocked on an owner action**. Do not mark something live until it is verifiable from a
clean environment.

## Live

| Channel | What | Verify |
|---|---|---|
| PyPI | `pip install gpuless` · `gpuless-mcp` | `pip download gpuless==0.1.4 -d /tmp/x --no-deps` |
| PyPI | `uvx gpuless-mcp` (zero-install MCP server) | send an MCP `initialize` over stdio; expect `serverInfo` |
| Hugging Face | `LandonDepaul/bouncer-64m` (Apache-2.0 weights) | `hf download LandonDepaul/bouncer-64m` |
| GitHub | `Landon87/GPUless` (source, issues, README) | repo clone → `pip install -e cli` |

## Prepared, not yet submitted

- **Official MCP Registry** — `server.json` at the repo root, validated against
  `2025-09-29/server.schema.json`. Ownership marker `mcp-name: io.github.landon87/gpuless`
  is in `mcp/README.md`, which is what the PyPI verifier reads (so it only counts *after*
  the next release that includes it).
  Publish with:
  ```bash
  # macOS/Linux
  curl -L "https://github.com/modelcontextprotocol/registry/releases/latest/download/mcp-publisher_$(uname -s | tr '[:upper:]' '[:lower:]')_$(uname -m).tar.gz" | tar xz mcp-publisher
  ./mcp-publisher login github     # device flow — needs the owner's browser
  ./mcp-publisher publish          # reads ./server.json
  ```
  **Blocked on:** the GitHub device-flow login (interactive, owner only).

## Owner action required (web forms / PRs — cannot be automated)

Each of these needs a human submission or an account:

- **Smithery** — https://smithery.ai (connect GitHub, submit the repo)
- **Glama** — https://glama.ai/mcp/servers (submit, auto-indexes PyPI packages)
- **mcp.so** — https://mcp.so/submit (form)
- **PulseMCP** — https://pulsemcp.com/submit (form)
- **awesome-mcp-servers** — PR to `punkpeye/awesome-mcp-servers` adding one line under *Developer Tools*
- **Docker MCP Catalog** — needs a published image + a Docker Hub account

## Repeatable check

```bash
python3 -c "import json,urllib.request,jsonschema; \
 s=json.load(urllib.request.urlopen('https://static.modelcontextprotocol.io/schemas/2025-09-29/server.schema.json')); \
 jsonschema.validate(json.load(open('server.json')), s); print('server.json OK')"
```

## Notes

- `serverInfo.version` used to come back empty from the MCP handshake; fixed in 0.1.5 by
  passing `version=` to `FastMCP`. Registries surface that field, so it mattered.
- The bundled trainer (`gpuless_mcp/factory/train_toolcall.py`) is what makes the PyPI
  package actually able to train. Verify after any packaging change:
  ```bash
  cd /tmp && python -c "from gpuless_mcp.paths import repo_root, trainer_path; \
  print(repo_root(), trainer_path().exists())"
  ```
  `repo_root()` should be `None` and the trainer should still exist.
