"""What a session keeps: one episode's ticks while it runs, its one-line record, and the end-of-session summary.

Moved out of runtime.py so it can be tested without an arm. Nothing here talks to hardware or the GPU;
the control loop calls `EpisodeRecorder.add` once per tick, which only appends to lists.
"""
from __future__ import annotations

import numpy as np

from live_imitation.buffer import EpisodeData


def percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    p = np.percentile(arr, [0, 50, 95, 100])
    return {k: round(float(v), 2) for k, v in zip(("min", "median", "p95", "max"), p)}


class EpisodeRecorder:
    """The ticks of the episode being recorded."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.images: list[np.ndarray] = []
        self.third: list[np.ndarray] = []     # a third camera's view per tick, when one is on (archive only)
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []   # what was aimed for; differs from the action sent only under a goal time
        self.human: list[int] = []
        self.keep: list[int] = []
        self.timestamps: list[float] = []
        self.loads: list[np.ndarray] = []
        self.currents: list[np.ndarray] = []
        self.plans: list[tuple[int, np.ndarray, int]] = []  # (tick row, raw (8,5,6) candidates, chosen index)

    def __len__(self) -> int:
        return len(self.states)

    def add_plan(self, candidates: np.ndarray, choice: int) -> None:
        """Log a raw plan. Call BEFORE `add` on the same tick: its row is the tick about to be appended."""
        self.plans.append((len(self.states), candidates, choice))

    def drop_kept_tail(self, ticks: int) -> int:
        """Un-keep the last `ticks` ticks (the person reacts late: the motion had already gone wrong). Returns how many were kept."""
        tail = self.keep[-ticks:] if ticks > 0 else []
        dropped = sum(tail)
        if tail:
            self.keep[-len(tail):] = [0] * len(tail)
        return dropped

    def add(self, images, state, action, human: int, timestamp: float, loads, currents, keep: int = 0, target=None, third=None) -> None:
        if third is not None:
            self.third.append(third)
        self.targets.append(action if target is None else target)
        self.keep.append(keep)
        self.images.append(images)
        self.states.append(state)
        self.actions.append(action)
        self.human.append(human)
        self.timestamps.append(timestamp)
        self.loads.append(loads)
        self.currents.append(currents)

    def finish(self, episode_id: int, outcome_y: int) -> EpisodeData | None:
        """The recorded ticks as one episode, or None if nothing was recorded. Does not clear."""
        if not self.states:
            return None
        return EpisodeData(
            episode_id=episode_id,
            images=np.stack(self.images, axis=0),
            states=np.stack(self.states, axis=0),
            actions=np.stack(self.actions, axis=0),
            human=np.asarray(self.human, dtype=np.uint8),
            outcome_y=outcome_y,
            timestamps=np.asarray(self.timestamps, dtype=np.float64),
            loads_pct=np.stack(self.loads, axis=0),
            currents_ma=np.stack(self.currents, axis=0),
            plan_ticks=np.asarray([p[0] for p in self.plans], dtype=np.int32),
            plan_chunks=(
                np.stack([p[1] for p in self.plans], axis=0).astype(np.float32)
                if self.plans
                else np.zeros((0, 8, 5, 6), dtype=np.float32)
            ),
            plan_choice=np.asarray([p[2] for p in self.plans], dtype=np.int8),
            keep=np.asarray(self.keep, dtype=np.uint8),
            targets=np.stack(self.targets, axis=0),
            third=np.stack(self.third, axis=0) if len(self.third) == len(self.states) else None,
        )


def saved_home(session_dir) -> tuple[np.ndarray, str] | None:
    """The Home pose a saved session used, and where it was read from. Sessions written before the pose was saved
    still hold it: every episode starts from Home, so it is the median of their first recorded poses."""
    import json
    from pathlib import Path

    session_dir = Path(session_dir)
    if session_dir.parent.name == "snapshots":   # a snapshot of a network taken during a session: the session's Home
        session_dir = session_dir.parent.parent
    summary = session_dir / "session_summary.json"
    if summary.exists():
        home = json.loads(summary.read_text()).get("home_q")
        if home is not None:
            return np.asarray(home, dtype=np.float32), "saved Home pose"
    starts = [np.load(f)["states"][0] for f in sorted(session_dir.glob("ep_*.npz"))]
    if not starts:
        return None
    return np.median(np.asarray(starts, dtype=np.float32), axis=0), f"median start pose of {len(starts)} episodes"


def episode_record(ep: EpisodeData, grad_steps: int, buffer_frames: int) -> dict:
    """One episode's line in the session summary."""
    t_len = len(ep.states)
    h1_cnt = int(ep.human.sum())
    arm_track_max = float(np.max(np.abs(ep.actions[:, :5] - ep.states[:, :5])))
    arm_load_max = float(np.nanmax(np.abs(ep.loads_pct[:, :5]))) if np.isfinite(ep.loads_pct[:, :5]).any() else 0.0
    arm_curr_max = float(np.nanmax(ep.currents_ma[:, :5])) if np.isfinite(ep.currents_ma[:, :5]).any() else 0.0
    return {
        "episode_id": ep.episode_id,
        "outcome_y": ep.outcome_y,
        "steps": t_len,
        "h1_steps": h1_cnt,
        "h1_fraction": round(h1_cnt / max(1, t_len), 3),
        "kept_steps": int(ep.keep.sum()) if ep.keep is not None else 0,
        "grad_steps_at_end": grad_steps,
        "buffer_frames": buffer_frames,
        "arm_max_track_err_deg": round(arm_track_max, 2),
        "arm_max_load_pct": round(arm_load_max, 1),
        "arm_max_current_ma": round(arm_curr_max, 1),
    }


def session_summary(
    *, session_dir, cfg, trainer, buffer, archiver, mic_calibration, loop_work_ms, infer_latencies_ms,
    policy_lags_ms, cam_ages_ms, max_step_seen: float, arm_state: str, episodes: list[dict],
) -> dict:
    """Everything session_summary.json holds."""
    return {
        "session_dir": str(session_dir),
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "lock_after_episodes": cfg.lock_after_episodes,
        "stats_locked": trainer.stats_locked,
        "grad_steps": trainer.grad_steps,
        "grad_steps_per_sec": round(trainer.grad_steps_per_sec, 2),
        "train_step_ms_ema": round(trainer.train_step_ms_ema, 2) if trainer.train_step_ms_ema else None,
        "weights_version": trainer.weights_version,
        "final_loss_ema": round(trainer.loss_ema, 5) if trainer.loss_ema is not None else None,
        "non_finite_skips": trainer.non_finite_skips,
        "trainer_error": trainer.error,
        "buffer_frames_D_H": buffer.size,
        "success_episodes": buffer.success_episodes,
        "archived_episodes": archiver.saved_count,
        "archiver_errors": archiver.errors,
        "mic_calibration": mic_calibration,
        "loop_work_ms": {**percentiles(loop_work_ms), "misses_ge_50ms": int(sum(x >= 50.0 for x in loop_work_ms))},
        "inference_ms": {**percentiles(infer_latencies_ms), "queries": len(infer_latencies_ms)},
        "policy_lag_ms": percentiles(policy_lags_ms),
        "camera_max_age_ms": percentiles(cam_ages_ms),
        "max_step_cmd_deg": round(max_step_seen, 3),
        "arm_shutdown_state": arm_state,
        "episodes": episodes,
    }
