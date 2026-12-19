"""End-to-end stdio smoke test: spawn the server, initialize, list tools, call tools.

Run:  python3 tests/smoke_stdio.py [--route]
      --route also calls gpuless_route (needs torch + downloads the model once).
"""

import asyncio
import json
import os
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402


async def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "gpuless_mcp.server"],
        env=env,
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            names = sorted(t.name for t in tools.tools)
            print("tools:", names)
            assert "gpuless_route" in names and "gpuless_train" in names

            res = await s.call_tool("gpuless_guide", {})
            text = res.content[0].text
            print("guide chars:", len(text))
            assert "GPUless" in text

            res = await s.call_tool("gpuless_status", {})
            st = json.loads(res.content[0].text)
            print("status machine:", json.dumps(st.get("machine", {}))[:200])
            print("status runs:", st.get("runs"))

            if "--route" in sys.argv:
                res = await s.call_tool("gpuless_route", {"message": "start a 15 minute scan for new tokens"})
                print("route:", res.content[0].text[:400])

    print("SMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
