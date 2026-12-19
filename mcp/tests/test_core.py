"""Core self-tests for gpuless-mcp (no torch needed).

Run: python3 tests/test_core.py
"""

import os
import sys
import tempfile
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["GPULESS_HOME"] = tempfile.mkdtemp(prefix="gpuless-test-")

from gpuless_mcp import paths, runs as rl, bouncer as bn  # noqa: E402
from gpuless_mcp import server as sv  # noqa: E402

FAILS = []


def check(name, cond, extra=""):
    print(("PASS" if cond else "FAIL"), "-", name, extra)
    if not cond:
        FAILS.append(name)


def fn(tool):
    return getattr(tool, "fn", getattr(tool, "__wrapped__", tool))


def main():
    # paths
    check("gpuless_home created", paths.gpuless_home().is_dir())
    check("runs dir created", paths.runs_dir().is_dir())

    # run lifecycle: launch a trivial command, wait for the exit marker
    meta = rl.launch("selftest", "echo hello from gpuless")
    info = None
    for _ in range(20):
        time.sleep(0.4)
        info = rl.run_info(meta["id"])
        if info["status"] in ("finished", "failed", "stopped"):
            break
    check("run finished", info and info["status"] == "finished", f"({info and info['status']})")
    check("run exit code 0", info and info.get("exit_code") == "0")
    check("run log tail has output", info and "hello from gpuless" in (info.get("log_tail") or ""))
    check("list_runs sees it", any(r["id"] == meta["id"] for r in rl.list_runs(5)))

    # parser
    ok = bn.parse_calls('noise {"calls":[{"t":"scan_fire","a":{"minutes":15}}]} tail')
    check("parse_calls valid", ok == [{"t": "scan_fire", "a": {"minutes": 15}}])
    check("parse_calls garbage -> None", bn.parse_calls("not json") is None)

    # auto-fit heuristic (forced RAM via env)
    os.environ["GPULESS_FORCE_RAM_MB"] = "3000"
    fit = rl.auto_fit()
    check("auto_fit tight RAM", fit["batch"] == 1 and fit["max_len"] == 128, str(fit))
    os.environ["GPULESS_FORCE_RAM_MB"] = "16000"
    fit = rl.auto_fit()
    check("auto_fit big RAM", fit["batch"] >= 4 and fit["max_len"] >= 256, str(fit))
    del os.environ["GPULESS_FORCE_RAM_MB"]

    # guide + status + models via the actual tool functions
    g = fn(sv.gpuless_guide)()
    check("guide returns text", isinstance(g, str) and "GPUless" in g and "gpuless_route" in g)
    st = fn(sv.gpuless_status)()
    check("status snapshot", isinstance(st, dict) and "machine" in st and "runs" in st)
    md = fn(sv.gpuless_models)()
    check("models listing", isinstance(md, dict) and "models_dir" in md)
    one = fn(sv.gpuless_status)(meta["id"])
    check("status single run", isinstance(one, dict) and one.get("id") == meta["id"])

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
