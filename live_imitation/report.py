"""The numbers a report is built from: human effort in a live session, and the evaluations made of it.

Everything is read from files a session already writes (episode files, table_objects.jsonl, manifest.json,
eval_tries.jsonl). Nothing here draws; scripts/report.py does. Nothing touches the arm or the GPU.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from live_imitation.evaluation import IN_GOAL, NOT_SEEN, ON_TABLE, read_tries, summarize
from live_imitation.grasp import HELD_AT_END, LOST, NO_GRASP, RELEASED, episode_grasp
from live_imitation.session_manifest import read_manifest


def human_effort(human: np.ndarray, hz: float = 20.0) -> dict:
    """How much of one episode the person drove: seconds, share, and each separate takeover's length."""
    h = np.asarray(human).astype(bool)
    edges = np.diff(np.concatenate(([0], h.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return {
        "seconds": round(len(h) / hz, 2),
        "human_seconds": round(float(h.sum()) / hz, 2),
        "human_share": round(float(h.mean()), 3) if len(h) else 0.0,
        "takeovers": int(len(starts)),
        "takeover_seconds": [round(float(e - s) / hz, 2) for s, e in zip(starts, ends)],
    }


# How a try ended, combining what the camera saw afterwards with what the gripper felt during it.
IN_TRAY, MISSED, DROPPED, NEVER_GRASPED, NEVER_LET_GO, LEFT_ON_TABLE, OTHER = (
    "in the tray", "released outside the tray", "dropped", "never grasped", "never let go",
    "left on the table (gripper not recorded)", "stopped, out of view or not judged",
)
ENDINGS = (IN_TRAY, MISSED, DROPPED, NEVER_GRASPED, NEVER_LET_GO, LEFT_ON_TABLE, OTHER)


def ending(where: str, ended_by: str, stage: str | None) -> str:
    """One plain label for a try. `stage` is the gripper's story (grasp.grasp_stage), or None if it was not recorded."""
    if ended_by == "stopped":
        return OTHER
    if where == IN_GOAL:
        return IN_TRAY
    if stage == HELD_AT_END:
        return NEVER_LET_GO      # whatever the camera saw afterwards: the cube can fall out as the arm glides home
    if where == ON_TABLE:
        return {RELEASED: MISSED, LOST: DROPPED, NO_GRASP: NEVER_GRASPED}.get(stage, LEFT_ON_TABLE)
    return OTHER


CORRECTIONS_FILE = "corrections.json"


def corrections(session_dir: Path) -> dict[int, dict]:
    """Verdicts the person overruled after the session, by try number: {"11": {"success": true, "why": "..."}}.

    The recorded tries are never edited; the report applies these on top and says how many it applied.
    """
    path = Path(session_dir) / CORRECTIONS_FILE
    return {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}


def with_endings(session_dir: Path, tries: list[dict]) -> list[dict]:
    """The tries of one evaluation session, each with its grasp stage and its ending, hand corrections applied."""
    session_dir, out = Path(session_dir), []
    fixed = corrections(session_dir)
    for t in tries:
        if t["index"] in fixed:
            c = fixed[t["index"]]
            where = IN_GOAL if c["success"] else (ON_TABLE if t["verdict"]["where"] == IN_GOAL else t["verdict"]["where"])
            t = {**t, "success": bool(c["success"]), "corrected": c.get("why", ""), "recorded_success": t["success"],
                 "verdict": {**t["verdict"], "where": where, "success": bool(c["success"])}}
        files = sorted(session_dir.glob(f"ep_{t['episode_id']:04d}_y*.npz"))
        grasp = episode_grasp(files[0]) if files else {"stage": None, "holds": []}
        out.append({**t, "grasp_stage": grasp["stage"], "holds": grasp["holds"],
                    "ending": ending(t["verdict"]["where"], t["ended_by"], grasp["stage"])})
    return out


def count_endings(tries: list[dict]) -> dict[str, int]:
    return {name: n for name in ENDINGS if (n := sum(t.get("ending") == name for t in tries))}


def _planned_spots(session_dir: Path) -> dict[int, dict]:
    path = session_dir / "table_objects.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["episode_id"]: r["planned"] for r in rows if r.get("planned")}


def live_episodes(session_dir: Path, hz: float = 20.0) -> list[dict]:
    """One row per saved episode: its outcome, the spot it was planned for, and the person's effort in it."""
    session_dir = Path(session_dir)
    spots = _planned_spots(session_dir)
    rows = []
    for path in sorted(session_dir.glob("ep_*.npz")):
        m = re.fullmatch(r"ep_(\d+)_y(\d)\.npz", path.name)
        if not m:
            continue
        episode_id = int(m.group(1))
        with np.load(path) as z:
            effort = human_effort(z["human"], hz)      # only this array is read, not the pictures
            has_gripper = "loads_pct" in z.files
            review_s = round(float(z["review_s"]), 1) if "review_s" in z.files else None
            learn_s = round(float(z["learn"].sum()) / hz, 1) if "learn" in z.files else None
            network_s = round(float((z["learn"] & (1 - z["human"])).sum()) / hz, 1) if "learn" in z.files else None
        grasp = episode_grasp(path) if has_gripper else {"stage": None, "holds": []}
        planned = spots.get(episode_id) or {}
        rows.append({"episode_id": episode_id, "outcome_y": int(m.group(2)), "spot": planned.get("name"),
                     "role": planned.get("role"), **effort, "review_seconds": review_s, "learned_seconds": learn_s,
                     "learned_network_seconds": network_s, "grasps": len(grasp["holds"]), "grasp_stage": grasp["stage"],
                     "grasps_lost": sum(h["ended"] == LOST for h in grasp["holds"])})
    return rows


def effort_summary(rows: list[dict], demonstrations: int = 2) -> dict:
    """Human effort over a live session. The first `demonstrations` successful episodes are driven on purpose,
    so they are counted apart from corrections made while the network drives."""
    done = 0
    demo_ids = set()
    for r in rows:
        if done < demonstrations and r["outcome_y"] == 1:
            demo_ids.add(r["episode_id"])
            done += 1
    demos = [r for r in rows if r["episode_id"] in demo_ids]
    live = [r for r in rows if r["episode_id"] not in demo_ids]
    lengths = [s for r in live for s in r["takeover_seconds"]]
    successes = sum(r["outcome_y"] for r in live)
    correction = round(sum(r["human_seconds"] for r in live), 1)
    reviewed = [r for r in live if r.get("review_seconds") is not None]
    review = round(sum(r["review_seconds"] for r in reviewed), 1)
    return {
        "episodes": len(rows),
        "demonstration_episodes": len(demos),
        "demonstration_seconds": round(sum(r["human_seconds"] for r in demos), 1),
        "live_episodes": len(live),
        "live_successes": successes,
        "correction_seconds": correction,
        "correction_seconds_per_success": round(correction / successes, 1) if successes else None,
        # Time spent marking episodes in the review window: human effort too, counted beside the driving.
        "reviewed_episodes": len(reviewed),
        "review_seconds": review,
        "review_seconds_median": round(float(np.median([r["review_seconds"] for r in reviewed])), 1) if reviewed else None,
        "human_seconds_per_success": round((correction + review) / successes, 1) if successes else None,
        "learned_network_seconds": round(sum(r["learned_network_seconds"] or 0 for r in reviewed), 1),
        "live_seconds": round(sum(r["seconds"] for r in live), 1),
        "human_share_live": round(correction / max(1e-9, sum(r["seconds"] for r in live)), 3) if live else None,
        "takeovers": len(lengths),
        "takeover_seconds_median": round(float(np.median(lengths)), 1) if lengths else None,
        "grasps_lost": sum(r.get("grasps_lost", 0) for r in live),      # the cube slipped out of the gripper
        "episodes_without_takeover": sum(r["takeovers"] == 0 for r in live),
    }


def evaluations_of(live_session: Path, sessions_root: Path | None = None) -> list[dict]:
    """Every evaluation made of a live session's final network or of one of its snapshots, oldest network first.

    `after_episode` is the episode after which the network was saved (None for the final network).
    """
    live_session = Path(live_session).resolve()
    root = Path(sessions_root) if sessions_root else live_session.parent
    found = []
    for session in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = read_manifest(session)
        source = ((manifest or {}).get("settings") or {}).get("eval_from")
        if not source:
            continue
        source = Path(source)
        source = (source if source.is_absolute() else Path.cwd() / source).resolve()
        if source == live_session:
            after = None
        elif source.parent.name == "snapshots" and source.parent.parent == live_session:
            after = int(source.name.split("_")[1])
        else:
            continue
        tries = with_endings(session, read_tries(session))
        if tries:
            found.append({"session": session.name, "after_episode": after, "tries": tries, "summary": summarize(tries),
                          "code": ((manifest.get("git") or {}).get("short")), "layout": (manifest.get("layout") or {}).get("name")})
    return sorted(found, key=lambda e: (e["after_episode"] is None, e["after_episode"] or 0, e["session"]))


def learning_curve(evaluations: list[dict], final_episode: int) -> list[dict]:
    """Success by role against how many episodes the network had seen. Several evaluations of the same network are pooled."""
    by_point: dict[int, list[dict]] = {}
    for e in evaluations:
        by_point.setdefault(e["after_episode"] if e["after_episode"] is not None else final_episode, []).extend(e["tries"])
    return [{"after_episode": k, **{role: counts for role, counts in summarize(v)["by_role"].items()}, "all": summarize(v)["all"]}
            for k, v in sorted(by_point.items())]
