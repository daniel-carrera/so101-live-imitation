"""Keep the gripper off the arm's own column: the wrist may only flex as far as the elbow and roll allow.

The hand-marked contact poses (config/wrist_guard_contacts.json, scripts/capture_contacts.py) say that the
gripper touches when `elbow_flex + wrist_flex` reaches a value that depends on the wrist's roll and on little
else. The guard holds that sum under the contact value, less a margin, by lowering the wrist's command only:
fold the elbow further and the wrist backs off by the same amount.

  1. THE RULE (top): `guard_wrist` - pure math, unit-tested in tests/test_wrist_guard.py.
  2. THE MARKS (bottom): reading the marked poses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from live_imitation.contact_capture import CONTACTS_FILE

ELBOW, WRIST, ROLL = 2, 3, 4   # places in JOINT_NAMES


# =============================================================================
# 1. THE RULE
# =============================================================================

@dataclass
class WristGuard:
    mark_rolls: np.ndarray       # the roll of each marked contact pose, degrees
    mark_sums: np.ndarray        # elbow + wrist of each marked contact pose
    slope: float = 0.5           # degrees of sum a mark gives back per degree of roll away from its own
    margin: float = 5.0          # degrees kept clear of contact

    def sum_limit(self, roll: float) -> float:
        """The most elbow + wrist may be at this roll.

        Every mark speaks for its own roll exactly and for other rolls less and less, so a roll nobody
        marked is covered by its neighbours and one low mark is never averaged away. The lowest wins.
        """
        away = np.abs(float(roll) - self.mark_rolls) % 360.0
        away = np.minimum(away, 360.0 - away)                # roll wraps
        return float((self.mark_sums + self.slope * away).min()) - self.margin


def guard_wrist(cmd: np.ndarray, present: np.ndarray, guard: WristGuard, max_step: float) -> tuple[np.ndarray, float]:
    """Lower the wrist's command so that elbow + wrist stays under the limit for the commanded roll.

    `cmd` is the command about to be sent (already within `max_step` of `present`). Only the wrist changes.
    Returns the command and how many degrees the wrist was held back (0 = the guard did nothing).
    An arm that is already past the limit is brought out at no more than `max_step` a tick.
    """
    out = np.asarray(cmd, dtype=np.float32).copy()
    wrist_max = guard.sum_limit(out[ROLL]) - float(out[ELBOW])
    if out[WRIST] <= wrist_max:
        return out, 0.0
    asked = float(out[WRIST])
    out[WRIST] = max(wrist_max, float(present[WRIST]) - max_step)
    return out, asked - float(out[WRIST])


# =============================================================================
# 2. THE MARKS
# =============================================================================

def guard_from_marks(points: np.ndarray, slope: float = 0.5, margin: float = 5.0) -> WristGuard:
    """Shoulder lift is ignored: the lowest mark at any lift counts. Only the folded-toward-the-column side
    is used (elbow + wrist > 0); the flipped-over side is not guarded."""
    points = np.asarray(points, dtype=np.float64)
    total = points[:, ELBOW] + points[:, WRIST]
    if not (total > 0).any():
        raise ValueError("no contact poses on the folded side")
    return WristGuard(mark_rolls=points[total > 0, ROLL], mark_sums=total[total > 0], slope=slope, margin=margin)


def load_guard(calibration: dict | None, path: Path = CONTACTS_FILE, margin: float = 5.0) -> WristGuard:
    """The guard for the marked poses. `calibration` is the follower's, as stored beside the poses: a pose in
    degrees means a different place on a recalibrated arm, so a changed calibration is refused."""
    stored = json.loads(Path(path).read_text())
    if calibration is not None and stored.get("calibration") != calibration:
        raise ValueError(
            f"{path} was marked with a different follower calibration, so its poses no longer match the arm. "
            "Mark them again with scripts/capture_contacts.py --fresh."
        )
    return guard_from_marks(np.array([p["q_deg"] for p in stored["points"]]), margin=margin)
