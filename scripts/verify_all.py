#!/usr/bin/env python3
"""Run pytest, the independent cross-verification audit and compile checks in one command."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(label: str, cmd: list[str]) -> int:
    print(f"\n=== {label} ===", flush=True)
    p = subprocess.run(cmd, cwd=str(ROOT))
    print(f"[{label}] exit code = {p.returncode}", flush=True)
    return p.returncode


def main() -> int:
    code = run_step("compileall", [sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts"])
    code |= run_step("pytest", [sys.executable, "-m", "pytest", "-q"])
    code |= run_step("independent_audit", [sys.executable, "-m", "resilience_twin", "audit"])
    if code != 0:
        print("\nVerification FAILED — inspect steps above.", flush=True)
        return code
    print("\nAll verification layers passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
