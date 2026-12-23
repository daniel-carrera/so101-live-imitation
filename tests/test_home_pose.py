#!/usr/bin/env python3
"""A session saves its Home pose, and another session (or an evaluation) can load it and glide there with 'g'.

    python tests/test_home_pose.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_rig import START_Q, Script
from live_imitation.session_io import saved_home
from test_live_loop_dry_run import run

DEMO = {5: "n", 8: " ", 10: " ", 72: "w", 80: "q"}

if __name__ == "__main__":
    # 1. A plain session: Home is where the arm rested at launch, and it is written to the summary.
    first, _, first_dir = run(Script(keys=dict(DEMO), driving=[(10, 72)]), snapshot_every=0)
    assert np.allclose(first["home_q"], START_Q, atol=0.01) and first["home_from"] is None
    home, note = saved_home(first_dir)
    assert np.allclose(home, START_Q, atol=0.01) and note == "saved Home pose"
    base = first["baseline"]
    assert np.allclose(base["arm_at_launch_q"], START_Q, atol=0.01) and len(base["front_picture_lab"]) == 3 and len(base["wrist_picture_lab"]) == 3
    print("ok  a session saves the Home pose it used, the arm's pose at launch and each camera's brightness and colour")

    # 2. A session from before the pose was saved: Home is recovered from where its episodes started.
    summary_file = first_dir / "session_summary.json"
    old = json.loads(summary_file.read_text())
    wanted = (START_Q + np.array([6.0, -4.0, 3.0, 5.0, -2.0, 0.0])).round(2)
    del old["home_q"]
    summary_file.write_text(json.dumps(old))
    home, note = saved_home(first_dir)
    assert np.allclose(home, START_Q, atol=1.0) and note.startswith("median start pose of 1")
    print("ok  an older session's Home is recovered from its episodes' start poses")

    # 3. Another session loads a saved Home that differs from where the arm rests; 'g' glides there before the episode.
    old["home_q"] = [float(v) for v in wanted]
    summary_file.write_text(json.dumps(old))
    keys = {3: "g", 60: "n", 63: " ", 65: " ", 127: "w", 135: "q"}
    second, rig, second_dir = run(Script(keys=keys, driving=[(65, 127)]), snapshot_every=0, home_from=first_dir)
    start = np.load(second_dir / "ep_0001_y1.npz")["states"][0]
    assert np.abs(start - wanted).max() < 1.0, (start, wanted)
    assert np.allclose(second["home_q"], wanted, atol=0.01) and second["home_from"] == str(first_dir)
    assert rig.biggest_jump <= 15.0 + 1e-3, rig.biggest_jump
    print(f"ok  'g' glided to the loaded Home ({np.abs(START_Q - wanted).max():.0f} deg away) and the episode started within {np.abs(start - wanted).max():.2f} deg of it")
    for d in (first_dir, second_dir):
        shutil.rmtree(d.parent, ignore_errors=True)
    print("home pose test passed")
