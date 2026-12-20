#!/usr/bin/env python3
"""The report's numbers, and that its picture gets drawn, from a made-up session with known answers."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from live_imitation.evaluation import IN_GOAL, NOT_SEEN, ON_TABLE, EvalLog, Try, Verdict
from live_imitation.report import (
    DROPPED, IN_TRAY, LEFT_ON_TABLE, MISSED, NEVER_GRASPED, NEVER_LET_GO, OTHER, effort_summary, ending, evaluations_of,
    human_effort, learning_curve, live_episodes,
)
from live_imitation.session_manifest import write_manifest

SPOTS = [("A2", "practice"), ("A3", "practice"), ("B1", "practice"), ("A1", "test")]
LAYOUT_FILE = Path(__file__).resolve().parents[1] / "config" / "layouts" / "cube_6_3.json"


def test_human_effort_counts_seconds_and_separate_takeovers():
    h = np.array([0] * 20 + [1] * 40 + [0] * 20 + [1] * 10 + [0] * 10)        # 5 s at 20 Hz: a 2 s and a 0.5 s takeover
    assert human_effort(h) == {"seconds": 5.0, "human_seconds": 2.5, "human_share": 0.5, "takeovers": 2, "takeover_seconds": [2.0, 0.5]}
    assert human_effort(np.ones(40))["takeover_seconds"] == [2.0]             # human from the first tick to the last
    assert human_effort(np.zeros(40))["takeovers"] == 0 and human_effort(np.array([]))["human_share"] == 0.0


def _live_session(root: Path) -> Path:
    """Six episodes: two demonstrations, then shares 50%, 25%, 0% and a failed one at 100%."""
    session = root / "20260101_000000"
    session.mkdir(parents=True)
    plans = [(1, 1, [1] * 200), (2, 1, [0] * 20 + [1] * 180), (3, 1, [0] * 100 + [1] * 100),
             (4, 1, [0] * 60 + [1] * 20 + [0] * 60 + [1] * 30 + [0] * 30), (5, 1, [0] * 200), (6, 0, [1] * 100)]
    with (session / "table_objects.jsonl").open("w") as f:
        for episode_id, y, human in plans:
            np.savez(session / f"ep_{episode_id:04d}_y{y}.npz", human=np.array(human, dtype=np.uint8))
            name, role = SPOTS[(episode_id - 1) % 3]
            f.write(json.dumps({"episode_id": episode_id, "objects": [], "planned": {"name": name, "role": role}}) + "\n")
    (session / "session_summary.json").write_text(json.dumps({"lock_after_episodes": 2}))
    write_manifest(session, {"eval_from": None}, purpose="baseline")
    return session


def _gripper(kind: str) -> dict:
    """An episode file's gripper columns: 3 s open, then a 4 s hold that is released, kept, or never happens."""
    q = np.full((200, 6), 55.0, dtype=np.float32)
    a, load = q.copy(), np.full((200, 6), 3.0, dtype=np.float32)
    if kind != "none":
        q[60:140, 5], a[60:140, 5], load[60:140, 5] = 14.6, 2.0, 25.0
        if kind == "kept":
            q[140:, 5], a[140:, 5], load[140:, 5] = 14.6, 2.0, 25.0
    return {"states": q, "actions": a, "loads_pct": load}


def _evaluation(root: Path, name: str, source: Path, wins: dict[str, int], tries_per_spot: int = 2) -> None:
    session = root / name
    write_manifest(session, {"eval_from": source}, purpose="eval", layout_path=LAYOUT_FILE)
    log, i = EvalLog(session), 0
    for spot, role in SPOTS:
        for k in range(tries_per_spot):
            i += 1
            ok = k < wins.get(spot, 0)
            verdict = Verdict(IN_GOAL, True, {"to_goal_mm": 0.0}) if ok else (
                Verdict(ON_TABLE, False, {"object_mm": [70.0 + 10 * i, 60.0], "to_goal_mm": 80.0, "moved_mm": 3.0}) if k % 2
                else Verdict(NOT_SEEN, False))
            log.add(Try(i, i, spot, role, "time_limit", 30.0, verdict, None))
            np.savez(session / f"ep_{i:04d}_y0.npz", human=np.zeros(200, np.uint8),
                     **_gripper("released" if ok else "none" if k % 2 else "kept"))


def test_ending_combines_the_camera_and_the_gripper():
    assert ending("in_goal", "time_limit", "released") == IN_TRAY
    assert ending("on_table", "time_limit", "released") == MISSED
    assert ending("on_table", "time_limit", "lost") == DROPPED
    assert ending("on_table", "key_f", "no_grasp") == NEVER_GRASPED
    assert ending("not_seen", "time_limit", "held_at_end") == NEVER_LET_GO
    assert ending("on_table", "time_limit", "held_at_end") == NEVER_LET_GO      # it fell out as the arm glided home
    assert ending("in_goal", "time_limit", "held_at_end") == IN_TRAY
    assert ending("on_table", "time_limit", None) == LEFT_ON_TABLE              # an old episode with no gripper recording
    assert ending("not_seen", "time_limit", "no_grasp") == OTHER                # gone, and never held: knocked out of view
    assert ending("in_goal", "stopped", "released") == OTHER and ending("not_judged", "time_limit", "released") == OTHER


def test_live_episodes_and_effort_summary():
    with tempfile.TemporaryDirectory() as tmp:
        rows = live_episodes(_live_session(Path(tmp)))
        assert [r["episode_id"] for r in rows] == [1, 2, 3, 4, 5, 6] and [r["spot"] for r in rows] == ["A2", "A3", "B1", "A2", "A3", "B1"]
        assert [r["human_share"] for r in rows] == [1.0, 0.9, 0.5, 0.25, 0.0, 1.0] and rows[3]["takeovers"] == 2
        s = effort_summary(rows, demonstrations=2)
        assert s["demonstration_episodes"] == 2 and s["demonstration_seconds"] == 19.0
        assert s["live_episodes"] == 4 and s["live_successes"] == 3
        assert s["correction_seconds"] == 12.5 and s["correction_seconds_per_success"] == 4.2     # 5 + 2.5 + 0 + 5 s over 3 successes
        assert s["takeovers"] == 4 and s["takeover_seconds_median"] == 3.2 and s["episodes_without_takeover"] == 1
        assert s["human_share_live"] == round(12.5 / 35.0, 3)
        assert s["reviewed_episodes"] == 0 and s["review_seconds"] == 0 and s["human_seconds_per_success"] == 4.2


def test_review_time_counts_as_human_effort():
    rows = [{"episode_id": i, "outcome_y": 1, "human_seconds": 10.0, "seconds": 10.0, "takeovers": 1, "takeover_seconds": [10.0]} for i in (1, 2)]
    rows += [{"episode_id": 3, "outcome_y": 1, "human_seconds": 4.0, "seconds": 20.0, "takeovers": 1, "takeover_seconds": [4.0],
              "review_seconds": 6.0, "learned_network_seconds": 5.5},
             {"episode_id": 4, "outcome_y": 0, "human_seconds": 2.0, "seconds": 20.0, "takeovers": 1, "takeover_seconds": [2.0],
              "review_seconds": 9.0, "learned_network_seconds": 1.5}]
    s = effort_summary(rows, demonstrations=2)
    assert s["reviewed_episodes"] == 2 and s["review_seconds"] == 15.0 and s["review_seconds_median"] == 7.5
    assert s["correction_seconds_per_success"] == 6.0 and s["human_seconds_per_success"] == 21.0 and s["learned_network_seconds"] == 7.0


def test_a_failed_first_episode_is_not_a_demonstration():
    rows = [{"episode_id": 1, "outcome_y": 0, "human_seconds": 9.0, "seconds": 9.0, "takeovers": 1, "takeover_seconds": [9.0]},
            {"episode_id": 2, "outcome_y": 1, "human_seconds": 8.0, "seconds": 8.0, "takeovers": 1, "takeover_seconds": [8.0]}]
    s = effort_summary(rows, demonstrations=1)
    assert s["demonstration_seconds"] == 8.0 and s["correction_seconds"] == 9.0 and s["correction_seconds_per_success"] is None


def test_evaluations_are_found_and_ordered_into_a_curve():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        live = _live_session(root)
        (live / "snapshots" / "ep_0005").mkdir(parents=True)
        _evaluation(root, "20260102_000003", live, {"A2": 2, "A3": 2, "B1": 1, "A1": 1})                 # the final network
        _evaluation(root, "20260102_000001", live / "snapshots" / "ep_0005", {"A2": 1})                  # an earlier snapshot
        _evaluation(root, "20260102_000002", root / "some_other_session", {"A2": 2, "A1": 2})            # not of this session
        found = evaluations_of(live)
        assert [(e["session"], e["after_episode"]) for e in found] == [("20260102_000001", 5), ("20260102_000003", None)]
        final = found[1]["tries"]
        assert [t["ending"] for t in final] == [IN_TRAY, IN_TRAY, IN_TRAY, IN_TRAY, IN_TRAY, NEVER_GRASPED, IN_TRAY, NEVER_GRASPED]
        assert [t["ending"] for t in found[0]["tries"]][:4] == [IN_TRAY, NEVER_GRASPED, NEVER_LET_GO, NEVER_GRASPED]
        curve = learning_curve(found, final_episode=6)
        assert [p["after_episode"] for p in curve] == [5, 6]
        assert (curve[0]["practice"]["successes"], curve[0]["practice"]["tries"], curve[0]["test"]["successes"]) == (1, 6, 0)
        assert (curve[1]["practice"]["successes"], curve[1]["test"]["successes"], curve[1]["test"]["tries"]) == (5, 1, 2)
        assert 0.43 < curve[1]["practice"]["low"] < 0.44 and curve[1]["all"]["tries"] == 8


def test_the_report_is_drawn_for_a_live_session_and_for_an_evaluation_alone():
    import report as report_script

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        live = _live_session(root)
        (live / "snapshots" / "ep_0005").mkdir(parents=True)
        _evaluation(root, "20260102_000001", live / "snapshots" / "ep_0005", {"A2": 1})
        _evaluation(root, "20260102_000003", live, {"A2": 2, "A3": 2, "B1": 1, "A1": 1})
        out = report_script.build(live)
        assert (live / "report.png").stat().st_size > 20_000 and json.loads((live / "report.json").read_text())["purpose"] == "baseline"
        assert out["human_effort"]["correction_seconds"] == 12.5 and len(out["learning_curve"]) == 2
        assert out["final_evaluation"]["all"]["successes"] == 6 and out["final_evaluation"]["ended"] == {IN_GOAL: 6, ON_TABLE: 2}
        assert out["final_endings"] == {IN_TRAY: 6, NEVER_GRASPED: 2} and out["final_tries"][0]["grasp_stage"] == "released"
        # The person overrules the camera on try 2 of the snapshot's evaluation; the recorded tries stay as they were.
        before = (root / "20260102_000001" / "eval_tries.jsonl").read_text()
        (root / "20260102_000001" / "corrections.json").write_text(json.dumps({"2": {"success": True, "why": "was in the tray"}}))
        fixed = report_script.build(root / "20260102_000001")
        assert fixed["final_evaluation"]["all"]["successes"] == 2 and fixed["final_endings"][IN_TRAY] == 2
        assert fixed["corrected_by_hand"] == [{"try": 2, "spot": "A2", "success": True, "why": "was in the tray"}]
        assert (root / "20260102_000001" / "eval_tries.jsonl").read_text() == before
        assert report_script.build(live)["learning_curve"][0]["practice"]["successes"] == 2
        (root / "20260102_000001" / "corrections.json").unlink()
        alone = report_script.build(root / "20260102_000001")
        assert alone["human_effort"] is None and alone["final_evaluation"]["all"]["tries"] == 8
        assert alone["final_endings"] == {IN_TRAY: 1, NEVER_GRASPED: 4, NEVER_LET_GO: 3}
        empty = root / "20260103_000000"                                       # a session with nothing in it still reports
        empty.mkdir()
        assert report_script.build(empty)["final_evaluation"] is None and (empty / "report.png").exists()
        if "--keep" in sys.argv:
            import shutil
            shutil.copy(live / "report.png", sys.argv[sys.argv.index("--keep") + 1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all report tests passed")
