#!/usr/bin/env python3
"""The wrist guard: no marked contact pose can be commanded, free poses are untouched, and the wrist yields.

    python tests/test_wrist_guard.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.contact_capture import CONTACTS_FILE
from live_imitation.wrist_guard import ELBOW, ROLL, WRIST, guard_from_marks, guard_wrist, load_guard

# [pan, lift, elbow, wrist, roll, gripper]: touches at sum 122 (roll -105), 145 (roll +75), and one flipped-over pose.
MARKS = np.array([
    [0.0, -37.0, 66.0, 56.0, -105.0, 2.0],
    [0.0, -103.0, 60.0, 85.0, 75.0, 2.0],
    [0.0, -77.0, -99.0, -104.0, 105.0, 2.0],
])

if __name__ == "__main__":
    g = guard_from_marks(MARKS, margin=5.0)

    # 1. The limit: exact at a mark's own roll, half a degree given back per degree of roll away, same at both ends.
    assert abs(g.sum_limit(-105.0) - (122.0 - 5.0)) < 1e-6
    assert abs(g.sum_limit(-75.0) - (122.0 + 15.0 - 5.0)) < 1e-6
    assert abs(g.sum_limit(75.0) - (145.0 - 5.0)) < 1e-6
    assert abs(g.sum_limit(180.0) - g.sum_limit(-180.0)) < 1e-6 and abs(g.sum_limit(190.0) - g.sum_limit(-170.0)) < 1e-6
    assert g.mark_sums.min() > 100.0                                   # the flipped-over pose (sum -203) is not in it
    print("ok  the limit is exact at a marked roll, loosens half a degree per degree of roll away, and wraps")

    # 2. A free pose is sent as it is.
    free = np.array([10.0, -40.0, 30.0, 40.0, 0.0, 50.0], dtype=np.float32)
    out, held = guard_wrist(free, free, g, max_step=15.0)
    assert held == 0.0 and np.array_equal(out, free)
    print("ok  a pose clear of the column is not changed")

    # 3. Asking for a marked contact pose: only the wrist is lowered, to 5 degrees short of contact.
    near = MARKS[0].astype(np.float32) - np.array([0, 0, 0, 8.0, 0, 0], dtype=np.float32)   # 3 deg inside the limit
    out, held = guard_wrist(MARKS[0], near, g, max_step=15.0)
    assert abs((out[ELBOW] + out[WRIST]) - 117.0) < 1e-4 and abs(held - 5.0) < 1e-4
    assert np.array_equal(np.delete(out, WRIST), np.delete(MARKS[0].astype(np.float32), WRIST))
    print("ok  a contact pose is refused: the wrist stops 5 degrees short and no other joint is touched")

    # 4. The wrist yields: fold the elbow 10 degrees more and the wrist's limit drops 10 degrees.
    folded = out.copy(); folded[ELBOW] += 10.0
    out2, _ = guard_wrist(folded, out, g, max_step=15.0)
    assert abs(out2[WRIST] - (out[WRIST] - 10.0)) < 1e-4
    # ... and rolling to a worse roll lowers it too.
    at_good = np.array([0.0, -103.0, 60.0, 80.0, 75.0, 2.0], dtype=np.float32)
    assert guard_wrist(at_good, at_good, g, 15.0)[1] == 0.0
    rolled = at_good.copy(); rolled[ROLL] = -90.0
    assert guard_wrist(rolled, at_good, g, 15.0)[1] > 0.0
    print("ok  folding the elbow or rolling toward a worse roll pushes the wrist back by as much as is needed")

    # 5. An arm already far past the limit comes out at no more than max_step a tick, and gets there.
    q = np.array([0.0, -103.0, 95.0, 58.0, -105.0, 2.0], dtype=np.float32)   # sum 153, limit 117
    for tick in range(6):
        nxt, _ = guard_wrist(q, q, g, max_step=15.0)        # the command is "hold where you are"
        assert q[WRIST] - nxt[WRIST] <= 15.0 + 1e-4
        q = nxt
    assert abs(q[ELBOW] + q[WRIST] - 117.0) < 1e-4
    print("ok  an arm that starts past the limit is brought out at the loop's step limit, never in one jump")

    # 6. The real marks, if they are on this machine: none of them can be commanded, and the file's calibration is checked.
    if CONTACTS_FILE.exists():
        stored = json.loads(CONTACTS_FILE.read_text())
        real = load_guard(stored["calibration"])
        P = np.array([p["q_deg"] for p in stored["points"]], dtype=np.float32)
        P = P[P[:, ELBOW] + P[:, WRIST] > 0]
        worst = min((p[ELBOW] + p[WRIST]) - (o[ELBOW] + o[WRIST])
                    for p in P for o in [guard_wrist(p, p - np.eye(6, dtype=np.float32)[WRIST] * 60, real, 1e9)[0]])
        assert worst >= real.margin - 1e-3, worst
        changed = json.loads(json.dumps(stored["calibration"])); changed["wrist_flex"]["range_min"] += 40
        try:
            load_guard(changed)
            raise AssertionError("a changed calibration was accepted")
        except ValueError:
            pass
        print(f"ok  all {len(P)} marked poses are refused with at least {worst:.1f} degrees to spare; a changed calibration is refused")
        print("    limit on elbow + wrist by roll: " + "  ".join(f"{r:+.0f}:{real.sum_limit(r):.0f}" for r in range(-180, 180, 45)))
    else:
        print("--  no marked poses on this machine: the check against them was skipped")
    print("wrist guard test passed")
