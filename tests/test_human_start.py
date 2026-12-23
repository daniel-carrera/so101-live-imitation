#!/usr/bin/env python3
"""'m' starts an episode with the arm holding, even once the network is training: nothing is planned and the arm
does not move until the person takes over. After they hand back it holds again: the network never drives an
episode started with 'm'. 'n' is unchanged.

    python tests/test_human_start.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_rig import FakeViewer, Script
from test_live_loop_dry_run import run

SCRIPT = Script(
    keys={
        5: "n", 8: " ", 10: " ", 72: "w",          # episode 1: a demonstration
        76: "n", 79: " ", 81: " ", 143: "w",       # episode 2: a demonstration, after which the network trains
        230: "m",                                  # episode 3: started with 'm' ...
        290: " ", 292: " ",                        # ... 3 s later the person takes over ...
        330: " ", 380: "w",                        # ... hands back; the arm holds; success
        390: "n", 430: "w",                        # episode 4: started with 'n', the network drives from the start
        435: "q",
    },
    driving=[(10, 72), (81, 143), (292, 330)],
)

if __name__ == "__main__":
    summary, rig, session = run(SCRIPT, snapshot_every=0)
    assert summary["trainer_error"] is None and [e["outcome_y"] for e in summary["episodes"]] == [1, 1, 1, 1]
    ep3, ep4 = np.load(session / "ep_0003_y1.npz"), np.load(session / "ep_0004_y1.npz")
    h3, plans3 = ep3["human"].astype(bool), ep3["plan_ticks"]
    first_human = int(np.argmax(h3))
    assert first_human >= 55, first_human                                   # about 3 s of holding first
    assert len(plans3) == 0, plans3[:3]                                     # the network planned nothing in this episode
    sent, held = ep3["actions"][:first_human], ep3["states"][:first_human]
    assert np.abs(sent - sent[0]).max() == 0.0                              # one unchanging hold command
    assert np.abs(held - held[0]).max() < 1.0, np.abs(held - held[0]).max() # the arm stayed where it was
    last_human = len(h3) - 1 - int(np.argmax(h3[::-1]))
    after = ep3["actions"][last_human + 1:]
    assert len(after) >= 40, len(after)                                     # about 2.5 s between the hand-back and 'w'
    assert np.abs(after - ep3["actions"][last_human]).max() == 0.0          # held at the person's last command
    assert np.abs(ep3["states"][-1] - ep3["actions"][last_human]).max() < 1.0  # and the arm settled there
    print(f"ok  'm': the arm held for {first_human} ticks before the takeover and {len(after)} after the hand-back, with no plan")
    assert ep4["plan_ticks"].min() <= 1 and not ep4["human"].any()
    print("ok  'n': the network drove from the first tick, as before")
    assert any("HOLDING [you start]" in b for b in FakeViewer.banners)
    print("ok  the viewer said the arm was holding for the person")
    shutil.rmtree(session.parent, ignore_errors=True)
    print("human start test passed")
