"""Testing a trained network: which tries to run, how each one ended, and the success rates.

A try is one attempt at one spot with no help. After it the table finder looks at the table and `judge`
says how it ended. Every try is one line in <session>/eval_tries.jsonl.

What counts as success belongs to the task, not to this file. A layout names its rule:

    "task": {"success": "object_in_goal", "goal": "tray"}

and `judge` looks the rule up in RULES. A new task (stacking, sorting by colour, pushing to a line) adds one
function with @rule("its_name") and names it in its layout; nothing else changes. A layout with no task, or
with "success": "person", leaves the decision to the w / f key.

Nothing here touches the arm, the cameras or the GPU, so all of it is tested without them.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from typing import Callable
from pathlib import Path

import numpy as np

from live_imitation.placement import Layout, Spot
from live_imitation.table_objects import TableReading

TRIES_FILE = "eval_tries.jsonl"

# How a try can end, from the table's point of view. A rule may use its own words as well.
IN_GOAL = "in_goal"        # the object is inside the goal (the tray)
ON_TABLE = "on_table"      # the object is on the table, outside the goal
NOT_SEEN = "not_seen"      # the object is nowhere the camera can measure: still in the gripper, or off the table
NOT_JUDGED = "not_judged"  # the table could not be measured (tags hidden or moved), or the task has no rule


class EvalPlan:
    """Every spot, a fixed number of times, in an order shuffled from a seed (the same seed gives the same order).

    Has the same `number` and `spot` as placement.SpotPlan, so the guide window shows it the same way.
    """

    def __init__(self, layout: Layout, tries_per_spot: int, seed: int = 0) -> None:
        self.layout = layout
        self.tries_per_spot = int(tries_per_spot)
        self.order = [i for i in range(len(layout.spots)) for _ in range(self.tries_per_spot)]
        random.Random(seed).shuffle(self.order)
        self.done_count = 0

    @property
    def finished(self) -> bool:
        return self.done_count >= len(self.order)

    @property
    def number(self) -> int:
        return self.order[min(self.done_count, len(self.order) - 1)]

    @property
    def spot(self) -> Spot:
        return self.layout.spots[self.number]

    def try_done(self) -> None:
        self.done_count += 1

    def progress(self) -> str:
        if self.finished:
            return f"all {len(self.order)} tries done"
        return f"try {self.done_count + 1} of {len(self.order)}: {self.spot.name} ({self.spot.role})"


@dataclass(frozen=True)
class Verdict:
    where: str                 # IN_GOAL, ON_TABLE, NOT_SEEN, NOT_JUDGED, or a rule's own word
    success: bool | None       # None: the table gives no answer, so the person's key decides
    measured: dict = field(default_factory=dict)   # whatever the rule measured, in mm (kept in the results file)


RULES: dict[str, Callable[..., Verdict]] = {}


def rule(name: str):
    """Register a way of judging success under the name a layout's "task" uses."""
    def register(fn):
        RULES[name] = fn
        return fn
    return register


def find_object(reading: TableReading, label: str):
    """The smallest thing of that colour, as in the placement guide: a hand or the arm is larger."""
    matches = [o for o in reading.objects if o.label.split("-")[0] == label]
    return min(matches, key=lambda o: o.size_mm[0] * o.size_mm[1], default=None)


@rule("person")
def _person(reading, layout, task, start_near_mm=None) -> Verdict:
    return Verdict(NOT_JUDGED, None)


@rule("object_in_goal")
def _object_in_goal(reading: TableReading, layout: Layout, task: dict, start_near_mm=None) -> Verdict:
    """Success when the object's outline centre is inside the named goal.

    The outline's centre is used, not the nearest point: a tray's wall hides the object's base.
    """
    goal = layout.goal(task["goal"])
    found = find_object(reading, task.get("object", layout.object_label))
    if found is None:
        return Verdict(NOT_SEEN, False)
    to_goal = goal.distance_mm(found.centre_mm)
    measured = {"object_mm": [round(v, 1) for v in found.centre_mm], "to_goal_mm": round(to_goal, 1)}
    if start_near_mm is not None:   # how far the object's nearest point is from where it started
        measured["moved_mm"] = round(float(np.hypot(found.near_mm[0] - start_near_mm[0], found.near_mm[1] - start_near_mm[1])), 1)
    where = IN_GOAL if to_goal == 0.0 else ON_TABLE
    return Verdict(where, where == IN_GOAL, measured)


def task_rule(layout: Layout) -> str:
    """The name of the layout's success rule. Raises if the layout names one that does not exist."""
    name = layout.task.get("success", "person")
    if name not in RULES:
        raise ValueError(f"Layout '{layout.name}' asks for success rule '{name}'; known rules: {sorted(RULES)}")
    return name


def judge(reading: TableReading | None, layout: Layout, start_near_mm: tuple[float, float] | None = None) -> Verdict:
    """How the try ended, by the layout's own rule. Call with the arm out of the picture (at home)."""
    name = task_rule(layout)
    if reading is None and name != "person":
        return Verdict(NOT_JUDGED, None)    # the table could not be measured: fall back on the person's key
    return RULES[name](reading, layout, layout.task, start_near_mm)


class JudgeWorker:
    """Measures the table on a background thread, so the 20 Hz loop never waits for it.

    `start` notes where the object is when a try begins; `end` judges the try; `poll` hands back finished
    verdicts. If the table cannot be measured, the verdict is NOT_JUDGED and the person's key decides.
    """

    def __init__(self, layout: Layout, reference_path: Path, say=print) -> None:
        import queue
        import threading

        import cv2

        from live_imitation.table_objects import TableError, TableFinder

        self.layout = layout
        self._finder = None
        if task_rule(layout) != "person":
            try:
                if not Path(reference_path).exists():
                    raise TableError("no empty-table picture (run: python scripts/table_check.py --set-empty)")
                finder = TableFinder()
                finder.set_reference(cv2.imread(str(reference_path)))
                self._finder = finder
            except (TableError, OSError, ValueError) as err:
                say(f"The table will not be judged, only your w / f key: {err}")
        self._starts: dict[int, tuple[float, float]] = {}
        self._jobs: queue.Queue = queue.Queue()
        self._done: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="eval-judge", daemon=True)
        self._thread.start()

    def start(self, episode_id: int, frame_bgr) -> None:
        self._jobs.put(("start", episode_id, frame_bgr))

    def end(self, episode_id: int, frame_bgr) -> None:
        self._jobs.put(("end", episode_id, frame_bgr))

    def poll(self) -> list[tuple[int, Verdict]]:
        out = []
        while not self._done.empty():
            out.append(self._done.get_nowait())
        return out

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(timeout=2.0)

    def _read(self, frame_bgr):
        try:
            return self._finder.find(frame_bgr) if self._finder is not None else None
        except Exception:  # noqa: BLE001 - a measurement must never stop the session
            return None

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            kind, episode_id, frame = job
            reading = self._read(frame)
            if kind == "start":
                found = find_object(reading, self.layout.task.get("object", self.layout.object_label)) if reading else None
                if found is not None:
                    self._starts[episode_id] = found.near_mm
                continue
            try:
                verdict = judge(reading, self.layout, self._starts.get(episode_id))
            except Exception:  # noqa: BLE001
                verdict = Verdict(NOT_JUDGED, None)
            self._done.put((episode_id, verdict))


@dataclass(frozen=True)
class Try:
    index: int               # 1-based, in the order run
    episode_id: int
    spot: str
    role: str                # "practice" or "test"
    ended_by: str            # "time_limit", "key_w", "key_f" or "stopped"
    seconds: float
    verdict: Verdict
    human_says: int | None   # 1 / 0 from the w / f key, None if no key was pressed

    @property
    def success(self) -> bool:
        """The rule's answer; the person's key only where the rule has none. A try the person stopped never counts."""
        if self.ended_by == "stopped":
            return False
        if self.verdict.success is None:
            return self.human_says == 1
        return self.verdict.success


class EvalLog:
    """Appends each try to <session>/eval_tries.jsonl as it happens, so a crash loses nothing."""

    def __init__(self, session_dir: Path) -> None:
        self.path = Path(session_dir) / TRIES_FILE
        self.tries: list[Try] = []

    def add(self, t: Try) -> None:
        self.tries.append(t)
        with self.path.open("a") as f:
            f.write(json.dumps({**asdict(t), "success": t.success}) + "\n")


def evaluated_name(path: Path | str) -> str:
    """What was evaluated, as text: a session ("20261219_130925") or a snapshot of one ("20261219_130925/ep_0010")."""
    path = Path(path)
    return f"{path.parent.parent.name}/{path.name}" if path.parent.name == "snapshots" else path.name


def read_tries(session_dir: Path) -> list[dict]:
    path = Path(session_dir) / TRIES_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def interval(successes: int, tries: int, z: float = 1.96) -> tuple[float, float]:
    """The range a success rate plausibly lies in (95% Wilson interval). Honest about small numbers:
    5 out of 5 gives 57% to 100%, not 100%."""
    if tries == 0:
        return 0.0, 1.0
    p = successes / tries
    centre = (p + z * z / (2 * tries)) / (1 + z * z / tries)
    half = z * np.sqrt(p * (1 - p) / tries + z * z / (4 * tries * tries)) / (1 + z * z / tries)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def summarize(tries: list[dict]) -> dict:
    """Success counts overall, by role and by spot, each with its plausible range, and how tries ended."""

    def count(rows: list[dict]) -> dict:
        n, k = len(rows), sum(bool(r["success"]) for r in rows)
        low, high = interval(k, n)
        return {"successes": k, "tries": n, "rate": round(k / n, 3) if n else None, "low": round(low, 3), "high": round(high, 3)}

    def group(key: str) -> dict:
        return {name: count([r for r in tries if r[key] == name]) for name in dict.fromkeys(r[key] for r in tries)}

    both = [r for r in tries if r["human_says"] is not None and r["verdict"]["success"] is not None]
    return {
        "all": count(tries),
        "by_role": group("role"),
        "by_spot": group("spot"),
        "ended": {w: sum(r["verdict"]["where"] == w for r in tries) for w in dict.fromkeys(r["verdict"]["where"] for r in tries)},
        "stopped_by_person": sum(r["ended_by"] == "stopped" for r in tries),
        "finder_agrees_with_person": {
            "judged_by_both": len(both),
            "agree": sum(int(r["verdict"]["success"]) == r["human_says"] for r in both),
        },
    }
