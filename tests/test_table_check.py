#!/usr/bin/env python3
"""The table check keeps every run, and keeps an empty-table picture when it is replaced. Camera swapped for drawn views.

    python tests/test_table_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import table_check
from test_table_objects import _camera_view, _flat_table


def run(view, *args: str) -> int:
    table_check.grab_overhead = lambda *_: view.copy()
    sys.argv = ["table_check.py", *args]
    code = table_check.main()
    time.sleep(1.1)          # runs are named to the second
    return code


if __name__ == "__main__":
    empty = _camera_view(_flat_table([]))
    cube = _camera_view(_flat_table([((60.0, 80.0), 30.0, (40, 90, 220))]))
    with tempfile.TemporaryDirectory() as tmp:
        table_check.EMPTY_TABLE_PICTURE = Path(tmp) / "empty_table.png"
        table_check.CHECKS_DIR = Path(tmp) / "checks"
        checks = table_check.CHECKS_DIR

        assert run(empty, "--set-empty") == 0 and not list(checks.glob("empty_table_until_*"))   # nothing to replace yet
        assert run(cube) == 0 and run(empty) == 0
        assert run(cube * 0) == 1                                   # tags not visible: cannot measure, still kept
        assert run(cube, "--set-empty") == 0                        # replaces the first empty-table picture
        kept = list(checks.glob("empty_table_until_*.png"))
        assert len(kept) == 1 and (cv2.imread(str(kept[0])) == empty).all()
        assert (cv2.imread(str(table_check.EMPTY_TABLE_PICTURE)) == cube).all()

        lines = [json.loads(line) for line in (checks / "checks.jsonl").read_text().splitlines()]
        assert [e["kind"] for e in lines] == ["set_empty", "check", "check", "check", "set_empty"]
        assert len(lines[1]["objects"]) == 1 and lines[2]["objects"] == [] and "error" in lines[3]
        assert lines[4]["replaced"] == kept[0].name and lines[0]["replaced"] is None
        assert all((checks / e["picture"]).exists() and len(e["picture_lab"]) == 3 for e in lines)
        assert len(list(checks.glob("*_raw.png"))) == 5 and len(list(checks.glob("*_marked.jpg"))) == 2
        assert (cv2.imread(str(checks / lines[1]["picture"])) == cube).all()
    print("ok  every check is kept with its picture and numbers; a replaced empty-table picture is kept too")
    print("table check test passed")
