#!/usr/bin/env python3
"""Marking contact poses for the wrist guard: only a still arm is kept, and the file survives undo and restart.

    python tests/test_contact_capture.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.contact_capture import ContactLog, StillWindow

NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
HZ = 30.0

if __name__ == "__main__":
    # 1. Still only after a whole window of readings that stay within the tolerance.
    w = StillWindow(window_s=0.35, tol=1.5)
    q = np.array([0.0, -60.0, 80.0, 40.0, 0.0, 10.0])
    w.push(0.0, q)
    assert w.spread() is None and not w.is_still()
    for i in range(1, 9):                     # 0.27 s: less than a window
        w.push(i / HZ, q + 0.2 * (i % 2))
    assert not w.is_still()
    for i in range(9, 14):
        w.push(i / HZ, q + 0.2 * (i % 2))
    assert w.is_still() and w.spread() <= 0.2 + 1e-9
    assert np.abs(w.mean() - q).max() <= 0.2
    print("ok  a held arm counts as still once a whole window has been read, and its pose is the window's mean")

    # 2. One joint moving at 30 deg/s is not still; it is again a window after it stops.
    t = 14 / HZ
    for i in range(12):
        q = q + np.array([0, 0, 0, 1.0, 0, 0])
        t += 1 / HZ
        w.push(t, q)
    assert not w.is_still() and w.spread() > 5.0
    for i in range(5):
        t += 1 / HZ
        w.push(t, q)
    assert not w.is_still()                   # the window still holds the end of the move
    for i in range(8):
        t += 1 / HZ
        w.push(t, q)
    assert w.is_still() and np.allclose(w.mean(), q)
    print("ok  a moving joint refuses the mark, and the arm is still again a window after it stops")

    # 3. The file: kept after every change, undo removes the last, a restart continues, a changed calibration refuses.
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "contacts.json"
        cal = {"wrist_flex": {"id": 4, "range_min": 859, "range_max": 3158}}
        log = ContactLog(path, NAMES, cal)
        assert log.add(q, [1, 2, 3, 4, 5, 6]) == 1
        assert log.add(q + 1, [2, 3, 4, 5, 6, 7]) == 2
        assert len(json.loads(path.read_text())["points"]) == 2
        assert log.undo()["raw"] == [2, 3, 4, 5, 6, 7]
        again = ContactLog(path, NAMES, cal)
        assert len(again.points) == 1 and again.points[0]["raw"] == [1, 2, 3, 4, 5, 6]
        assert np.allclose(again.points[0]["q_deg"], q, atol=0.01)
        assert again.undo() is not None and again.undo() is None
        again.add(q, [1, 2, 3, 4, 5, 6])
        moved = {"wrist_flex": {"id": 4, "range_min": 900, "range_max": 3158}}
        try:
            ContactLog(path, NAMES, moved)
            raise AssertionError("a changed calibration was accepted")
        except ValueError:
            pass
    print("ok  poses are on disk after every change, undo and restart work, and a changed calibration is refused")
    print("contact capture test passed")
