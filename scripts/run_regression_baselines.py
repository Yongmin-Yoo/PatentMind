#!/usr/bin/env python3
"""Standalone entrypoint for Section 5.4 regression weighting baselines (K-fold CV)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from patentmind.cli import main

if __name__ == "__main__":
    sys.exit(main(["regress", *sys.argv[1:]]))
