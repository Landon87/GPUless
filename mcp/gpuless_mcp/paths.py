"""Filesystem locations for gpuless-mcp.

Everything user-specific lives under ~/.gpuless (override with GPULESS_HOME):
    ~/.gpuless/models/   downloaded model files (bouncer-64m, ...)
    ~/.gpuless/runs/     training runs (one directory per run)
"""

from __future__ import annotations

import os
from pathlib import Path


def gpuless_home() -> Path:
    d = Path(os.environ.get("GPULESS_HOME", str(Path.home() / ".gpuless")))
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    d = gpuless_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs_dir() -> Path:
    d = gpuless_home() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def repo_root() -> Path | None:
    """Best-effort GPUless source checkout (needed for the training factory)."""
    candidates = []
    env = os.environ.get("GPULESS_REPO")
    if env:
        candidates.append(Path(env))
    # this file lives at <repo>/mcp/gpuless_mcp/paths.py
    candidates.append(Path(__file__).resolve().parents[2])
    candidates.append(Path.cwd())
    for c in candidates:
        try:
            if (c / "factory" / "train_toolcall.py").exists():
                return c
        except OSError:
            continue
    return None
