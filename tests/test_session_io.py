#!/usr/bin/env python3
"""Episode recording and the per-episode record, without an arm."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.session_io import EpisodeRecorder, episode_record, percentiles


def _tick(rec: EpisodeRecorder, i: int, human: int, off: float = 0.0) -> None:
    q = np.full(6, float(i), dtype=np.float32)
    rec.add(np.full((2, 140, 140, 3), i, dtype=np.uint8), q, q + off, human, 100.0 + i * 0.05,
            np.full(6, 10.0 + i, dtype=np.float32), np.full(6, 100.0 + i, dtype=np.float32))


def test_empty_recorder_gives_no_episode():
    rec = EpisodeRecorder()
    assert len(rec) == 0 and rec.finish(1, 1) is None


def test_ticks_come_back_in_order_with_the_right_shapes():
    rec = EpisodeRecorder()
    for i in range(7):
        _tick(rec, i, human=int(i >= 4))
    ep = rec.finish(episode_id=3, outcome_y=1)
    assert len(rec) == 7 and ep.episode_id == 3 and ep.outcome_y == 1
    assert ep.images.shape == (7, 2, 140, 140, 3) and ep.images.dtype == np.uint8
    assert ep.states.shape == ep.actions.shape == ep.loads_pct.shape == ep.currents_ma.shape == (7, 6)
    assert ep.human.tolist() == [0, 0, 0, 0, 1, 1, 1] and ep.human.dtype == np.uint8
    assert ep.states[:, 0].tolist() == list(range(7)) and np.allclose(np.diff(ep.timestamps), 0.05)
    assert ep.plan_chunks.shape == (0, 8, 5, 6) and len(ep.plan_ticks) == 0      # no plans: still a well-shaped array


def test_a_plan_is_logged_against_the_tick_it_was_made_on():
    rec = EpisodeRecorder()
    for i in range(6):
        if i in (1, 5):                                   # the loop logs the plan, then appends that tick
            rec.add_plan(np.full((8, 5, 6), float(i), dtype=np.float64), choice=i % 8)
        _tick(rec, i, human=0)
    ep = rec.finish(1, 0)
    assert ep.plan_ticks.tolist() == [1, 5] and ep.plan_choice.tolist() == [1, 5]
    assert ep.plan_chunks.shape == (2, 8, 5, 6) and ep.plan_chunks.dtype == np.float32
    assert ep.plan_chunks[1, 0, 0, 0] == 5.0


def test_clear_starts_a_new_episode():
    rec = EpisodeRecorder()
    rec.add_plan(np.zeros((8, 5, 6)), 0)
    _tick(rec, 0, 1)
    rec.clear()
    assert len(rec) == 0 and rec.plans == [] and rec.finish(2, 1) is None


def test_episode_record_numbers():
    rec = EpisodeRecorder()
    for i in range(10):
        _tick(rec, i, human=int(i < 3), off=2.5 if i == 6 else 0.5)
    rec.actions[6][5] += 40.0                              # the gripper (joint 6) is left out of the arm figures
    record = episode_record(rec.finish(4, 1), grad_steps=123, buffer_frames=456)
    assert record == {
        "episode_id": 4, "outcome_y": 1, "steps": 10, "h1_steps": 3, "h1_fraction": 0.3, "kept_steps": 0,
        "grad_steps_at_end": 123, "buffer_frames": 456,
        "arm_max_track_err_deg": 2.5, "arm_max_load_pct": 19.0, "arm_max_current_ma": 109.0,
    }, record


def test_episode_record_survives_missing_effort_readings():
    rec = EpisodeRecorder()
    q = np.zeros(6, dtype=np.float32)
    rec.add(np.zeros((2, 140, 140, 3), np.uint8), q, q, 0, 0.0, np.full(6, np.nan, np.float32), np.full(6, np.nan, np.float32))
    record = episode_record(rec.finish(1, 0), 0, 0)
    assert record["arm_max_load_pct"] == 0.0 and record["arm_max_current_ma"] == 0.0


def test_percentiles():
    assert percentiles([]) == {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    assert percentiles([1.0, 2.0, 3.0]) == {"min": 1.0, "median": 2.0, "p95": 2.9, "max": 3.0}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all session-io tests passed")
