#!/usr/bin/env python3
"""Which ticks the network learns from, under the baseline rule and under the 'approved' rule (the 'k' key)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.buffer import APPROVED, HUMAN_SUCCESS, extract_human_chunks, training_ticks
from live_imitation.session_io import EpisodeRecorder


def bits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text.replace(" ", "")], dtype=np.uint8)


HUMAN = bits("000 111 0000 00")
KEEP_ = bits("110 000 0110 00")


def test_baseline_rule_is_unchanged_and_ignores_keep():
    assert (training_ticks(HUMAN, KEEP_, 1) == HUMAN).all() and (training_ticks(HUMAN, None, 1, HUMAN_SUCCESS) == HUMAN).all()
    assert training_ticks(HUMAN, KEEP_, 0).sum() == 0                      # a failed episode teaches nothing


def test_approved_rule_adds_kept_ticks_in_a_successful_episode():
    assert (training_ticks(HUMAN, KEEP_, 1, APPROVED) == bits("110 111 0110 00")).all()
    assert (training_ticks(HUMAN, None, 1, APPROVED) == HUMAN).all()        # an old episode with no keep recording


def test_approved_rule_keeps_good_parts_of_a_failed_episode():
    assert (training_ticks(HUMAN, KEEP_, 0, APPROVED) == bits("110 111 0110 00")).all()


def test_a_stretch_still_going_when_the_episode_fails_is_left_out():
    assert (training_ticks(bits("0110 0011"), bits("0000 0000"), 0, APPROVED) == bits("0110 0000")).all()   # takeover ran into the failure
    assert (training_ticks(bits("0110 0000"), bits("0000 0111"), 0, APPROVED) == bits("0110 0000")).all()   # kept stretch ran into it
    assert (training_ticks(bits("0110 0011"), bits("0000 0000"), 1, APPROVED) == bits("0110 0011")).all()   # a success keeps its ending
    assert training_ticks(bits("1111"), None, 0, APPROVED).sum() == 0 and len(training_ticks(bits(""), None, 0, APPROVED)) == 0


def test_a_reviewed_episode_uses_the_persons_marks_as_they_are():
    marks = bits("111 000 0000 11")
    assert (training_ticks(HUMAN, KEEP_, 1, APPROVED, learn=marks) == marks).all()
    assert (training_ticks(HUMAN, KEEP_, 0, APPROVED, learn=marks) == marks).all()      # failed, and its ending was marked on purpose
    assert (training_ticks(HUMAN, KEEP_, 1, HUMAN_SUCCESS, learn=marks) == HUMAN).all()  # the baseline rule ignores reviews


def test_an_unknown_rule_is_refused():
    try:
        training_ticks(HUMAN, KEEP_, 1, "everything")
    except ValueError:
        return
    raise AssertionError("an unknown rule was accepted")


def test_targets_do_not_run_past_the_end_of_a_kept_stretch():
    actions = np.arange(12, dtype=np.float32)[:, None].repeat(6, axis=1)
    learn = training_ticks(HUMAN, KEEP_, 1, APPROVED)
    idx, _, chunks, masks = extract_human_chunks(actions.copy(), actions, learn, horizon=5)
    assert list(idx) == [0, 1, 3, 4, 5, 7, 8]
    assert list(masks[1]) == [1, 0, 0, 0, 0] and chunks[1, 0, 0] == 1 and (chunks[1, 1:, 0] == 1).all()   # tick 1: only itself
    assert list(masks[2]) == [1, 1, 1, 0, 0]                                                               # tick 3: the takeover's three ticks


def test_the_recorder_drops_the_last_kept_ticks_on_a_late_tap():
    rec = EpisodeRecorder()
    z = np.zeros(6, np.float32)
    for k in [0, 1, 1, 1, 1, 1]:
        rec.add(np.zeros((2, 4, 4, 3), np.uint8), z, z, 0, 0.0, z, z, keep=k)
    assert rec.drop_kept_tail(2) == 2 and rec.keep == [0, 1, 1, 1, 0, 0]
    assert rec.drop_kept_tail(0) == 0 and rec.drop_kept_tail(10) == 3 and sum(rec.keep) == 0
    assert list(rec.finish(1, 1).keep) == [0] * 6
    rec.clear()
    assert rec.keep == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all training-tick tests passed")
