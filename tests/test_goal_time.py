#!/usr/bin/env python3
"""Goal time: while the network drives, the arm is sent part of the way from its last command to the network's
target (the paper's --goal-time). With 1 nothing changes. The person's driving is never blended.

    python tests/test_goal_time.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_rig import Script
from test_live_loop_dry_run import run

KEYS = {
    5: "n", 8: " ", 10: " ", 72: "w",          # episode 1: a demonstration
    76: "n", 79: " ", 81: " ", 143: "w",       # episode 2: a demonstration, after which the network trains
    230: "n", 300: " ", 320: " ", 342: " ", 400: "w",   # episode 3: network, a takeover, network again
    405: "q",
}
DRIVING = [(10, 72), (81, 143), (320, 342)]


def episode3(goal_time: float):
    summary, rig, session = run(Script(keys=dict(KEYS), driving=list(DRIVING)), snapshot_every=0, goal_time=goal_time)
    assert summary["trainer_error"] is None
    z = np.load(session / "ep_0003_y1.npz")
    out = {k: z[k].astype(np.float64) for k in ("actions", "targets", "states", "human")}
    shutil.rmtree(session.parent, ignore_errors=True)
    return out, rig


if __name__ == "__main__":
    plain, _ = episode3(1.0)
    assert np.array_equal(plain["actions"], plain["targets"])
    print("ok  goal time 1: what is sent is the target, on every tick")

    for goal in (2.0, 3.0):
        ep, rig = episode3(goal)
        sent, target, human = ep["actions"], ep["targets"], ep["human"].astype(bool)
        assert np.array_equal(sent[human], target[human])                 # the person's driving passes straight through
        auto = np.flatnonzero(~human)
        follows = auto[1:][np.diff(auto) == 1]                            # ticks whose previous tick was not the person's either
        expected = sent[follows - 1] + (target[follows] - sent[follows - 1]) / goal
        blended = np.abs(sent[follows] - expected).max(axis=1) < 0.02     # float32 rounding only
        straight = np.abs(sent[follows] - target[follows]).max(axis=1) == 0.0   # holding while the leader syncs: not the network's
        assert (blended | straight).all(), np.abs(sent[follows] - expected).max(axis=1)[~(blended | straight)]
        moving = np.abs(target[follows] - sent[follows - 1]).max(axis=1) > 0.5
        assert (blended & moving).sum() > 40 and not (straight & moving & blended).any()
        gap = np.abs(sent[follows] - expected).max(axis=1)[blended].max()
        assert rig.biggest_jump <= 15.0 + 1e-3
        print(f"ok  goal time {goal:.0f}: each network tick is sent 1/{goal:.0f} of the way to its target ({len(follows)} ticks, worst gap {gap:.4f} deg); "
              "ticks that hold for a leader sync are sent as they are")
    print("goal time test passed")
