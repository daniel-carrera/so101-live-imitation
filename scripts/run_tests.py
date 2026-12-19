#!/usr/bin/env python3
"""Run every test and say which passed.

    python scripts/run_tests.py           # everything (about a minute; uses the GPU)
    python scripts/run_tests.py --fast    # skip the tests marked SLOW in their first lines (a few seconds)

Do not run the full set while a live session is running: it shares the GPU with the control loop.
Nothing here moves the arm or opens a camera. The hardware checks are scripts/gate1_test.py and gate2_test.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def is_slow(path: Path) -> bool:
    return "SLOW" in path.read_text()[:600]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="skip tests marked SLOW")
    ap.add_argument("-v", "--verbose", action="store_true", help="show each test's own output")
    args = ap.parse_args()

    rows, failed = [], []
    for test in sorted((REPO / "tests").glob("test_*.py")):
        if args.fast and is_slow(test):
            rows.append((test.name, "skipped (slow)", 0.0))
            continue
        t0 = time.perf_counter()
        out = subprocess.run([sys.executable, str(test)], cwd=REPO, capture_output=True, text=True)
        took = time.perf_counter() - t0
        ok = out.returncode == 0
        rows.append((test.name, "passed" if ok else "FAILED", took))
        if args.verbose or not ok:
            print(f"----- {test.name} -----\n{out.stdout[-4000:]}{out.stderr[-4000:]}")
        if not ok:
            failed.append(test.name)

    width = max(len(r[0]) for r in rows)
    for name, result, took in rows:
        print(f"{name:<{width}}  {result:<15} {took:5.1f} s" if took else f"{name:<{width}}  {result}")
    print(f"\n{'ALL PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
