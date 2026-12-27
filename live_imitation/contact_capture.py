"""Poses where the gripper touches the arm's own column, marked by hand for the wrist guard.

The person moves the limp follower until the gripper touches, holds it there and says a word (or taps SPACE).
A pose is kept only if the arm was still, so a noise while the arm is moving can never add a point.
The hardware side is scripts/capture_contacts.py; nothing here touches the arm or the microphone.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

CONTACTS_FILE = Path(__file__).resolve().parents[1] / "config" / "wrist_guard_contacts.json"


class StillWindow:
    """The arm's last `window_s` seconds of readings: is it being held still, and where?"""

    def __init__(self, window_s: float = 0.35, tol: float = 1.5):
        self.window_s = float(window_s)
        self.tol = float(tol)          # most any joint may wander inside the window (deg; gripper in its 0..100)
        self._samples: deque[tuple[float, np.ndarray]] = deque()

    def push(self, t: float, q: np.ndarray) -> None:
        self._samples.append((float(t), np.asarray(q, dtype=np.float64).copy()))
        # Keep one reading older than the window, so the readings kept always span all of it.
        while len(self._samples) >= 2 and self._samples[1][0] <= t - self.window_s:
            self._samples.popleft()

    def spread(self) -> float | None:
        """How far the most-moving joint wandered over the window; None until a whole window has been read."""
        if len(self._samples) < 2 or self._samples[-1][0] - self._samples[0][0] < self.window_s:
            return None
        qs = np.stack([q for _, q in self._samples])
        return float((qs.max(axis=0) - qs.min(axis=0)).max())

    def is_still(self) -> bool:
        spread = self.spread()
        return spread is not None and spread <= self.tol

    def mean(self) -> np.ndarray:
        return np.stack([q for _, q in self._samples]).mean(axis=0)


class ContactLog:
    """The marked poses, written to disk after every change so a crash loses nothing."""

    def __init__(self, path: Path, joint_names: tuple[str, ...], calibration: dict | None = None):
        self.path = Path(path)
        self.joint_names = tuple(joint_names)
        self.calibration = calibration   # the follower's calibration when the poses were marked: degrees mean nothing without it
        self.points: list[dict] = []
        if self.path.exists():
            stored = json.loads(self.path.read_text())
            if tuple(stored["joint_names"]) != self.joint_names:
                raise ValueError(f"{self.path} was written for joints {stored['joint_names']}")
            if calibration is not None and stored.get("calibration") not in (None, calibration):
                raise ValueError(
                    f"{self.path} was marked with a different follower calibration: its degrees no longer "
                    "match the arm. Move the file away (or pass --fresh) and mark the poses again."
                )
            self.points = stored["points"]

    def add(self, q_deg: np.ndarray, raw: list[int]) -> int:
        self.points.append({
            "q_deg": [round(float(v), 2) for v in q_deg],
            "raw": [int(v) for v in raw],
            "marked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.save()
        return len(self.points)

    def undo(self) -> dict | None:
        if not self.points:
            return None
        gone = self.points.pop()
        self.save()
        return gone

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "what": "follower poses where the gripper touches the arm's own column (scripts/capture_contacts.py)",
            "units": "degrees per joint, gripper 0..100; raw = encoder ticks",
            "joint_names": list(self.joint_names),
            "calibration": self.calibration,
            "points": self.points,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2) + "\n")
        tmp.replace(self.path)
