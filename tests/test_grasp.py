#!/usr/bin/env python3
"""Reading grasps from the gripper's recording. The traces are shaped like real ones from 2026-12-17 to 19:
a held 30 mm cube stalls the gripper near 14.6 with the command far below and the load at 20 to 50%."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.grasp import HELD_AT_END, LOST, NO_GRASP, RELEASED, find_holds, grasp_stage


def _trace(*parts):
    """Parts are (seconds, position, command, load); values may be numbers or (from, to) ramps."""
    cols = [[], [], []]
    for seconds, *values in parts:
        n = int(seconds * 20)
        for col, v in zip(cols, values):
            col.extend(np.linspace(*v, n) if isinstance(v, tuple) else [v] * n)
    return tuple(np.array(c) for c in cols)


OPEN = (3.0, 55.0, 55.0, 3.0)                 # open and waiting
CLOSING = (0.5, (55.0, 14.6), (55.0, 2.0), 30.0)
HOLDING = (6.0, 14.6, 2.0, 25.0)              # stopped by the cube: 12.6 short of the command
OPENING = (0.5, (14.6, 40.0), (2.0, 40.0), 5.0)
SNAPPED_SHUT = (2.0, 2.2, 2.0, 4.0)           # the cube left the jaws and they closed on nothing


def test_pick_and_place_is_one_hold_that_ends_released():
    holds = find_holds(*_trace(OPEN, CLOSING, HOLDING, OPENING, (2.0, 40.0, 40.0, 3.0)))
    assert len(holds) == 1 and holds[0].ended == RELEASED and holds[0].width == 14.6
    assert 3.4 <= holds[0].start_s <= 3.6 and 9.4 <= holds[0].end_s <= 9.7 and grasp_stage(holds) == RELEASED


def test_closing_on_nothing_is_no_grasp():
    # Real case (20261219_125855, try 1): the gripper follows its command all the way; gap under 3, load under 12%.
    closed_empty = _trace(OPEN, (0.5, (55.0, 7.0), (55.0, 6.0), 11.0), (5.0, 7.1, 6.5, 6.0), (0.5, (7.1, 30.0), (6.5, 30.0), 4.0))
    assert find_holds(*closed_empty) == [] and grasp_stage([]) == NO_GRASP
    assert find_holds(*_trace((10.0, 1.3, 0.2, 2.8))) == []          # resting closed against its own stop


def test_a_cube_that_slips_out_is_lost():
    holds = find_holds(*_trace(OPEN, CLOSING, HOLDING, (0.1, (14.6, 2.2), 2.0, 10.0), SNAPPED_SHUT))
    assert [h.ended for h in holds] == [LOST] and grasp_stage(holds) == LOST


def test_never_letting_go_is_held_at_end():
    # Real case (20261219_130925): the network raised its command toward where the gripper already was
    # (gap fell to about 1, load to about 8%) and never opened. It still held the cube.
    easing = (20.0, 15.6, (6.0, 14.5), (40.0, 8.0))
    holds = find_holds(*_trace(OPEN, CLOSING, (1.0, 14.6, 5.8, 50.0), easing))
    assert len(holds) == 1 and holds[0].ended == HELD_AT_END and holds[0].end_s == 24.5


def test_two_grasps_are_two_holds_and_the_last_one_decides():
    regrasp = _trace(OPEN, CLOSING, (1.5, 15.3, 2.0, 30.0), OPENING, OPEN, CLOSING, HOLDING, OPENING)
    holds = find_holds(*regrasp)
    assert [h.ended for h in holds] == [RELEASED, RELEASED] and holds[0].width == 15.3 and holds[1].width == 14.6
    dropped_second = find_holds(*_trace(OPEN, CLOSING, (1.5, 15.3, 2.0, 30.0), OPENING, OPEN, CLOSING, HOLDING, (0.1, (14.6, 2.2), 2.0, 10.0), SNAPPED_SHUT))
    assert grasp_stage(dropped_second) == LOST


def test_a_brief_stall_or_missing_load_is_not_a_hold():
    assert find_holds(*_trace(OPEN, CLOSING, (0.3, 14.6, 2.0, 25.0), OPENING)) == []      # under half a second
    q, a, _ = _trace(OPEN, CLOSING, HOLDING, OPENING)
    assert find_holds(q, a, np.full(len(q), np.nan)) == []                                # no load readings: no claim
    assert find_holds(np.array([]), np.array([]), np.array([])) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all grasp tests passed")
