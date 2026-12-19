"""CLI tests — subprocess-driven, isolated GPULESS_HOME.

Run: python3 tests/test_cli.py
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import pathlib
import urllib.request

CLI_ROOT = pathlib.Path(__file__).resolve().parents[1]      # cli/
MCP_ROOT = CLI_ROOT.parent / "mcp"
ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.pathsep.join([str(CLI_ROOT), str(MCP_ROOT), ENV.get("PYTHONPATH", "")])
ENV["GPULESS_HOME"] = tempfile.mkdtemp(prefix="gpuless-cli-test-")

FAILS = []


def run(args, timeout=300):
    return subprocess.run([sys.executable, "-m", "gpuless.cli", *args],
                          capture_output=True, text=True, env=ENV, timeout=timeout)


def check(name, cond, extra=""):
    print(("PASS" if cond else "FAIL"), "-", name, extra)
    if not cond:
        FAILS.append(name)


def main():
    p = run(["--help"])
    check("help", p.returncode == 0 and "gpuless" in p.stdout)

    p = run(["train", "--help"])
    check("train help (auto-fit flags)", "--batch" in p.stdout and "--max-len" in p.stdout)

    p = run(["doctor"])
    check("doctor", "cpu cores" in p.stdout and "model files" in p.stdout, f"rc={p.returncode}")

    p = run(["setup", "--yes"])
    check("setup non-interactive", p.returncode == 0 and pathlib.Path(ENV["GPULESS_HOME"], "config.json").exists())

    p = run(["pull"])
    check("pull", p.returncode == 0 and "ready" in p.stdout, p.stdout[-80:])

    p = run(["models"])
    check("models", p.returncode == 0 and "bouncer" in p.stdout)

    p = run(["route", "--json", "remind me to call mom at 6"], timeout=300)
    ok = False
    try:
        r = json.loads(p.stdout)
        calls = r.get("calls") or []
        ok = bool(calls) and calls[0].get("t") == "reminder"
    except Exception:
        pass
    check("route json (reminder)", ok, (p.stdout or p.stderr)[:100])

    p = run(["train", "--task", "clitest", "--cmd", "echo cli-train-ok"])
    check("train launch", "training started" in p.stdout, p.stdout[:80])
    rid = None
    for line in p.stdout.splitlines():
        if line.startswith("training started:"):
            rid = line.split(":", 1)[1].strip()
    time.sleep(2)
    if rid:
        p2 = run(["runs", rid])
        check("runs detail", "finished" in p2.stdout, p2.stdout[:80])
    else:
        check("runs detail", False, "no run id parsed")

    # serve smoke
    port = 18123
    srv = subprocess.Popen([sys.executable, "-m", "gpuless.cli", "serve", "--port", str(port)],
                           env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        healthy = False
        for _ in range(30):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    healthy = json.load(r).get("ok") is True
                    break
            except Exception:
                continue
        check("serve /health", healthy)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/route",
            data=json.dumps({"message": "show me my positions"}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                rr = json.load(r)
            check("serve /route", "calls" in rr, str(rr)[:90])
            creq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "start the fire scanner for 10 min"}]}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(creq, timeout=180) as r:
                cr = json.load(r)
            content = cr["choices"][0]["message"]["content"]
            check("serve /v1/chat/completions", "scan_fire" in content, content[:90])
        except Exception as e:
            check("serve /v1 (route)", False, str(e)[:90])
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {FAILS}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
