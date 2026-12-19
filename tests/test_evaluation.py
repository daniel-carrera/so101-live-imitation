#!/usr/bin/env python3
"""Evaluation without an arm: the order of tries, judging where the object ended up, and the success rates."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.evaluation import (
    IN_GOAL, NOT_JUDGED, NOT_SEEN, ON_TABLE, RULES, EvalLog, EvalPlan, Try, Verdict, interval, judge, read_tries, rule,
    summarize, task_rule,
)
from dataclasses import replace

from live_imitation.placement import Layout
from live_imitation.table_objects import TableObject, TableReading

LAYOUT = Layout.load(Path(__file__).resolve().parents[1] / "config" / "layouts" / "cube_6_3.json")
TRAY = LAYOUT.goals[0]


def _obj(label: str, centre, near=None, size=(30.0, 30.0)) -> TableObject:
    return TableObject(label, (255, 120, 0), tuple(centre), tuple(near or centre), size, np.zeros((4, 2), np.float32))


def _reading(*objects) -> TableReading:
    return TableReading(list(objects), 0.6, 0.5)


def test_plan_runs_every_spot_the_same_number_of_times():
    plan = EvalPlan(LAYOUT, tries_per_spot=5, seed=1)
    seen = []
    while not plan.finished:
        seen.append(plan.spot.name)
        plan.try_done()
    assert len(seen) == 45 and all(seen.count(s.name) == 5 for s in LAYOUT.spots)
    assert "all 45 tries done" in plan.progress() and plan.spot is not None      # still safe to show after the end


def test_plan_order_is_shuffled_but_repeatable():
    a, b, c = EvalPlan(LAYOUT, 3, seed=7).order, EvalPlan(LAYOUT, 3, seed=7).order, EvalPlan(LAYOUT, 3, seed=8).order
    assert a == b and a != c and a != sorted(a)
    assert EvalPlan(LAYOUT, 2, seed=0).progress().startswith("try 1 of 18: ")


def test_the_shipped_layout_names_the_tray_as_its_goal():
    assert TRAY.name == "tray" and TRAY.distance_mm(TRAY.centre_mm) == 0.0
    assert abs(TRAY.distance_mm((TRAY.centre_mm[0] + 36 + 10, TRAY.centre_mm[1])) - 10.0) < 1e-6
    assert all(TRAY.distance_mm(s.centre_mm) > 15 for s in LAYOUT.spots)          # no start spot counts as "in the tray"


def test_object_in_the_tray_is_a_success():
    # The real reading from 2026-12-19 with an object in the tray: outline centre (187.1, 97.9), nearest (189.8, 73.5).
    v = judge(_reading(_obj("orange", (187.1, 97.9), near=(189.8, 73.5), size=(38.0, 50.0))), LAYOUT, start_near_mm=(25.0, 60.0))
    assert v.where == IN_GOAL and v.success and v.measured["to_goal_mm"] == 0.0 and v.measured["moved_mm"] > 150


def test_object_left_on_the_table_is_measured():
    never_moved = judge(_reading(_obj("orange", (25.0, 75.0), near=(25.0, 61.0))), LAYOUT, start_near_mm=(25.0, 60.0))
    assert never_moved.where == ON_TABLE and never_moved.success is False and never_moved.measured["moved_mm"] == 1.0
    assert abs(never_moved.measured["to_goal_mm"] - (187.4 - 36 - 25.0)) < 0.2
    dropped = judge(_reading(_obj("orange", (140.0, 100.0))), LAYOUT, start_near_mm=(25.0, 60.0))
    assert dropped.where == ON_TABLE and dropped.measured["moved_mm"] > 100 and 11 < dropped.measured["to_goal_mm"] < 12


def test_object_not_seen_and_table_not_measured():
    assert judge(_reading(), LAYOUT) == Verdict(NOT_SEEN, False)                   # still in the gripper
    assert judge(_reading(_obj("blue", TRAY.centre_mm)), LAYOUT).where == NOT_SEEN  # another object is not ours
    assert judge(None, LAYOUT) == Verdict(NOT_JUDGED, None)                        # no measurement: the person's key decides


def test_success_is_the_tasks_rule_not_fixed():
    assert task_rule(LAYOUT) == "object_in_goal"
    in_tray = _reading(_obj("orange", TRAY.centre_mm))
    # A layout with no task leaves it to the person.
    by_hand = replace(LAYOUT, task={})
    assert task_rule(by_hand) == "person" and judge(in_tray, by_hand) == Verdict(NOT_JUDGED, None)
    # The same rule can watch another object.
    blue_task = replace(LAYOUT, task={"success": "object_in_goal", "goal": "tray", "object": "blue"})
    assert judge(in_tray, blue_task).where == NOT_SEEN and judge(_reading(_obj("blue", TRAY.centre_mm)), blue_task).success
    # A new task adds one function and names it in its layout.
    @rule("nothing_left_on_table")
    def _cleared(reading, layout, task, start_near_mm=None):
        return Verdict("cleared" if not reading.objects else "not_cleared", not reading.objects, {"left": len(reading.objects)})
    try:
        clearing = replace(LAYOUT, task={"success": "nothing_left_on_table"})
        assert judge(_reading(), clearing) == Verdict("cleared", True, {"left": 0})
        assert judge(in_tray, clearing).success is False
    finally:
        del RULES["nothing_left_on_table"]
    try:
        task_rule(replace(LAYOUT, task={"success": "no_such_rule"}))
        raise AssertionError("an unknown rule must be refused")
    except ValueError as err:
        assert "no_such_rule" in str(err)


def test_the_smallest_matching_thing_is_the_object():
    hand = _obj("orange-2", TRAY.centre_mm, size=(90.0, 120.0))
    cube = _obj("orange", (75.0, 75.0))
    assert judge(_reading(hand, cube), LAYOUT).where == ON_TABLE


def test_interval_is_honest_about_small_numbers():
    low, high = interval(5, 5)
    assert 0.55 < low < 0.58 and high == 1.0
    low, high = interval(0, 5)
    assert low == 0.0 and 0.42 < high < 0.45
    low, high = interval(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    assert interval(0, 0) == (0.0, 1.0)


def test_log_and_summary():
    with tempfile.TemporaryDirectory() as tmp:
        log = EvalLog(Path(tmp))
        inside, outside = Verdict(IN_GOAL, True, {"to_goal_mm": 0.0}), Verdict(ON_TABLE, False, {"to_goal_mm": 11.4})
        rows = [
            ("A2", "practice", "key_w", inside, 1), ("A2", "practice", "time_limit", outside, None),
            ("A1", "test", "time_limit", Verdict(NOT_SEEN, False), None), ("A1", "test", "key_w", outside, 1),
            ("B2", "test", "stopped", inside, None),
            ("C3", "test", "key_w", Verdict(NOT_JUDGED, None), 1),                # table not measured: the key decides
            ("C3", "test", "time_limit", Verdict(NOT_JUDGED, None), None),        # ... and with no key it is not a success
        ]
        for i, (spot, role, ended, verdict, human) in enumerate(rows, 1):
            log.add(Try(i, i, spot, role, ended, 12.5, verdict, human))
        tries = read_tries(Path(tmp))
        assert len(tries) == 7 and tries[0]["verdict"]["where"] == IN_GOAL and tries[0]["success"] is True
        assert tries[4]["success"] is False                                       # in the tray, but the person stopped it
        assert tries[5]["success"] is True and tries[6]["success"] is False
        s = summarize(tries)
        assert s["all"]["successes"] == 2 and s["all"]["tries"] == 7 and s["all"]["rate"] == 0.286
        assert s["by_role"]["practice"]["successes"] == 1 and s["by_role"]["test"]["successes"] == 1
        assert s["by_spot"]["A2"]["tries"] == 2 and s["by_spot"]["B2"]["tries"] == 1
        assert s["ended"] == {IN_GOAL: 2, ON_TABLE: 2, NOT_SEEN: 1, NOT_JUDGED: 2} and s["stopped_by_person"] == 1
        assert s["finder_agrees_with_person"] == {"judged_by_both": 2, "agree": 1}  # one 'w' the finder did not confirm
        assert read_tries(Path(tmp) / "missing") == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all evaluation tests passed")
