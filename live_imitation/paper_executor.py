"""How the paper turns a sampled plan into arm commands, for the paper's policy only (`--vision paper34`).

Ported from the authors' code (learner/policy.py `smooth` and `projector`; safety.py `constrain`,
`acceleration_ratio`, `pick`), with their defaults:
  1. the first of the 5 sampled targets is dropped: its tick already has a command;
  2. the other 4 are projected onto a quadratic that STARTS AT THE LAST COMMAND SENT (`poly2`);
  3. the first of the 8 candidates that passes the acceleration check is used, not the smoothest;
  4. its targets are clipped to the joint bounds and to a largest step per tick.
The live loop already asks for a plan on the tick the last command of the old one is sent, as the paper does,
so only `select_and_load` differs from ChunkExecutor. The step and acceleration limits are this rig's
(15 deg per tick; the paper's are for its own arms). Only the gripper has a joint bound here (0 to 100).
"""
from __future__ import annotations

import numpy as np

from live_imitation.robot import GRIPPER_IDX, NUM_JOINTS, ChunkExecutor

EXECUTE = 4
POLY2 = (1, 2)  # the powers of the tick number the smoothed plan may use beyond its start


def projector(steps: int = EXECUTE, powers: tuple[int, ...] = POLY2) -> np.ndarray:
    """Least-squares projector onto sum_p c_p n^p, n = 1..steps (the paper's `projector`)."""
    n = np.arange(1, steps + 1, dtype=float)[:, None]
    a = np.hstack([n**p for p in powers])
    return a @ np.linalg.pinv(a)


def smooth(chunks: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """(K, 4, 6) targets projected onto a quadratic that starts at `anchor`, the last command (the paper's `smooth`)."""
    return anchor + np.einsum("ij,kjd->kid", projector(chunks.shape[1]), chunks - anchor)


def constrain(actions: np.ndarray, start: np.ndarray, lo: np.ndarray, hi: np.ndarray, step: float) -> np.ndarray:
    """Clip each target to the joint bounds and to at most `step` from the previous target (the paper's `constrain`)."""
    out, prev = [], np.asarray(start, float)
    for a in actions:
        prev = np.clip(np.clip(np.clip(a, lo, hi), prev - step, prev + step), lo, hi)
        out.append(prev)
    return np.array(out)


def acceleration_ratio(commands: np.ndarray, start: np.ndarray, velocity: np.ndarray, rate: float, limit: float) -> float:
    """Largest |acceleration of the targets| over all steps and joints, as a fraction of the limit."""
    v = np.diff(np.vstack([start, commands]), axis=0) * rate
    a = np.diff(np.vstack([velocity, v]), axis=0) * rate
    return float(np.max(np.abs(a) / limit))


class PaperChunkExecutor(ChunkExecutor):
    """ChunkExecutor with the paper's smoothing, limits and choice of candidate. Give it the RAW sampled targets."""

    def select_and_load(self, candidates: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        chunks = np.asarray(candidates, dtype=np.float64)
        if chunks.ndim != 3 or chunks.shape[1] != 5 or chunks.shape[2] != NUM_JOINTS:
            raise ValueError(f"Expected candidates shape (K, 5, 6), got {chunks.shape}")
        anchor = np.asarray(anchor, dtype=np.float64)
        velocity = np.asarray(self.last_vel, dtype=np.float64)
        lo, hi = np.full(NUM_JOINTS, -np.inf), np.full(NUM_JOINTS, np.inf)
        lo[GRIPPER_IDX], hi[GRIPPER_IDX] = 0.0, 100.0
        accel_limit = self.max_step * self.control_hz**2

        smoothed = smooth(chunks[:, 1:, :], anchor)          # slot 0 dropped: its tick already has a command
        best, best_ratio, best_cmds = -1, np.inf, None
        for k, c in enumerate(smoothed):                     # the paper's `pick`: the first that passes
            if not np.isfinite(c).all():
                continue
            cmds = constrain(c, anchor, lo, hi, self.max_step)
            ratio = acceleration_ratio(cmds, anchor, velocity, self.control_hz, accel_limit)
            if ratio < best_ratio:
                best, best_ratio, best_cmds = k, ratio, cmds
            if ratio <= 1 + 1e-6:
                break
        if best_cmds is None:                                # every candidate was not a number: hold the last command
            best, best_cmds = 0, np.tile(anchor, (EXECUTE, 1))

        self._chunk = best_cmds.astype(np.float32)
        self.last_choice = best
        self.last_accel_ratio = best_ratio
        self._idx = 0
        return self._chunk
