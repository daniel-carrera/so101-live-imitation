"""What the gripper did in an episode, read from its recording: did it get hold of something, and how did that end.

The camera cannot see the object while the arm is over it, but the gripper servo can feel it. With an object
between the jaws the gripper stops short of where it is told to close, pushes (raised load), and stays put.
When the object leaves the jaws they snap further shut; when the gripper is opened they move apart.

    hold starts   position steady for half a second, more than 2 short of the command, load above 10%
    hold goes on  while the position stays within 2 of where it stopped
    hold ends     "released" if the jaws then open, "lost" if they close further (the object slipped out)
                  "held_at_end" if the episode ends first

Checked on 2026-12-19 against 20 recorded episodes (see tests/test_grasp.py for the numbers used).
Units are the gripper joint's own (0 closed to 100 open). Nothing here touches the arm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GAP_TO_START = 2.0     # position minus command, at the start of a hold
LOAD_TO_START = 10.0   # percent of the servo's load, at the start of a hold
STEADY = 0.5           # the position may not wander more than this during the half second that starts a hold
BAND = 2.0             # a hold lasts while the position stays this close to where it stopped
WINDOW_S = 0.5

NO_GRASP, LOST, RELEASED, HELD_AT_END = "no_grasp", "lost", "released", "held_at_end"


@dataclass(frozen=True)
class Hold:
    start_s: float
    end_s: float
    width: float        # the gripper position while holding: larger for a wider object
    ended: str          # RELEASED, LOST or HELD_AT_END


def find_holds(position: np.ndarray, command: np.ndarray, load_pct: np.ndarray, hz: float = 20.0) -> list[Hold]:
    """Every stretch of an episode in which the gripper had hold of something."""
    q, a = np.asarray(position, dtype=np.float64), np.asarray(command, dtype=np.float64)
    load = np.nan_to_num(np.abs(np.asarray(load_pct, dtype=np.float64)))
    n, w = len(q), max(2, int(round(WINDOW_S * hz)))
    holds, t = [], 0
    while t + w <= n:
        window = q[t:t + w]
        stalled = window.max() - window.min() <= STEADY and (window - a[t:t + w]).min() > GAP_TO_START and load[t:t + w].min() > LOAD_TO_START
        if not stalled:
            t += 1
            continue
        width = float(np.median(window))
        end = t + w
        while end < n and abs(q[end] - width) <= BAND:
            end += 1
        ended = HELD_AT_END if end >= n else (RELEASED if q[end] > width else LOST)
        holds.append(Hold(round(t / hz, 2), round(end / hz, 2), round(width, 1), ended))
        t = end
    return holds


def grasp_stage(holds: list[Hold]) -> str:
    """How far the episode got, from its last hold: NO_GRASP, LOST, RELEASED or HELD_AT_END."""
    return holds[-1].ended if holds else NO_GRASP


def episode_grasp(path) -> dict:
    """The holds in one saved episode file, and its stage."""
    with np.load(path) as z:
        holds = find_holds(z["states"][:, 5], z["actions"][:, 5], z["loads_pct"][:, 5])
    return {"stage": grasp_stage(holds), "holds": [h.__dict__ for h in holds]}
