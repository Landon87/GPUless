#!/usr/bin/env python3
"""Repo entry point for the training factory.

The real trainer ships INSIDE the package (`gpuless_mcp/factory/train_toolcall.py`)
so that `pip install gpuless` can train on a machine with no git checkout. This
shim keeps the historical repo path working for existing commands and docs.

Both paths run the same file — there is no second copy to drift.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "mcp"))

from gpuless_mcp.factory.train_toolcall import main  # noqa: E402

if __name__ == "__main__":
    main()
