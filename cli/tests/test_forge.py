"""Forge tests: unit + a live dry-run (needs a teacher key — GROQ_API_KEY or setup config).

Run: python3 tests/test_forge.py
"""

import json
import os
import sys
import tempfile
import pathlib

CLI_ROOT = pathlib.Path(__file__).resolve().parents[1]
MCP_ROOT = CLI_ROOT.parent / "mcp"
ENV = dict(os.environ)
ENV["GPULESS_HOME"] = tempfile.mkdtemp(prefix="gpuless-forge-test-")
os.environ["GPULESS_HOME"] = ENV["GPULESS_HOME"]

sys.path.insert(0, str(CLI_ROOT))
sys.path.insert(0, str(MCP_ROOT))

FAILS = []

TOOLS = [
    {"name": "search_web", "description": "search the web", "args": {"query": "str"}},
    {"name": "send_email", "description": "send an email", "args": {"to": "str", "subject": "str"}},
    {"name": "set_reminder", "description": "set a reminder", "args": {"what": "str", "when": "str"}},
]


def check(name, cond, extra=""):
    print(("PASS" if cond else "FAIL"), "-", name, extra)
    if not cond:
        FAILS.append(name)


def main():
    from gpuless import forge

    tf = pathlib.Path(ENV["GPULESS_HOME"]) / "tools.json"
    tf.write_text(json.dumps(TOOLS))
    tools = forge.load_tools(str(tf))
    check("load_tools", len(tools) == 3 and tools[0]["name"] == "search_web")
    check("catalog", "search_web{query:str}" in forge.catalog(tools))
    lp = forge.label_prompt(tools)
    check("label_prompt", "{rule}" in lp and "send_email" in lp)

    bad = pathlib.Path(ENV["GPULESS_HOME"]) / "bad.json"
    bad.write_text(json.dumps(TOOLS + [TOOLS[0]]))
    try:
        forge.load_tools(str(bad))
        check("dup names rejected", False)
    except SystemExit:
        check("dup names rejected", True)

    mcp = pathlib.Path(ENV["GPULESS_HOME"]) / "mcp.json"
    mcp.write_text(json.dumps({"tools": [
        {"name": "get_weather", "description": "weather",
         "inputSchema": {"properties": {"city": {"type": "string"}}}},
        {"name": "play_music", "description": "music",
         "inputSchema": {"properties": {"artist": {"type": "string"}}}},
    ]}))
    t2 = forge.load_tools(str(mcp))
    check("mcp-style schema", t2[0]["args"].get("city") == "string")

    rows = [{"rule": f"msg {i}", "calls": [{"t": "search_web", "a": {"query": "x"}}]} for i in range(30)]
    sft, ev = forge.build_rows(rows, lp)
    check("split sizes", len(sft) == 26 and len(ev) == 4, f"{len(sft)}/{len(ev)}")
    r0 = sft[0]
    check("row shape", r0["conversations"][0]["role"] == "user" and '"calls"' in r0["conversations"][1]["content"])

    key = forge.teacher_key()
    if not key:
        print("SKIP - live dry-run (no teacher key found)")
    else:
        res = forge.run_forge(str(tf), name="forgetest", samples=12, dry_run=True, verbose=True)
        d = pathlib.Path(res["dir"])
        ok = all((d / "data" / f).exists() for f in ("sft.jsonl", "eval.jsonl")) and (d / "config.json").exists()
        check("live dry-run files", ok, res.get("dir", ""))
        check("live dry-run samples", res.get("train", 0) >= 8 and res.get("eval", 0) >= 2,
              f"train={res.get('train')} eval={res.get('eval')}")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
