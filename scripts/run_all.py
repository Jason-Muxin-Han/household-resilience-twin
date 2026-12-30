#!/usr/bin/env python3
"""Convenience wrapper for running the Household Resilience Twin pipeline without module flags.

Examples:
  python scripts/run_all.py --mode full
  python scripts/run_all.py --mode quick
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from resilience_twin.cli import main  # noqa: E402


if __name__ == "__main__":
    args = sys.argv[1:] or ["all", "--mode", "full"]
    raise SystemExit(main(args))
