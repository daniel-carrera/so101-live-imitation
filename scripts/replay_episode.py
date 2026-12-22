#!/usr/bin/env python3
"""Replay one recorded demonstration on the follower with nobody driving (the paper's hands-free replay check).

    python scripts/replay_episode.py results/sessions/20261220_141116/ep_0001_y1.npz --targets measured
    python scripts/replay_episode.py results/sessions/20261220_141116/ep_0001_y1.npz --targets command
    python scripts/replay_episode.py results/sessions/20261220_141116/ep_0001_y1.npz --targets measured --dry-run

Two kinds of target can be replayed from the same episode:
  measured  the follower's measured position at the next tick. This is what the paper records as the action.
  command   the leader arm's command at that tick. This is what our sessions record as the action.

The paper's rule: if a hands-free replay of a demonstration does not do the task, a policy sending the same kind
of position targets will not learn it either. THIS SCRIPT MOVES THE FOLLOWER. The leader is never powered.
Keys while it runs: any key stops the replay and holds the arm where it is.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from live_imitation.robot import GRIPPER_IDX, CosineSyncRamp, RawKeyboard, RigConfig, SO101Rig  # noqa: E402

HZ = 20.0
JOINTS = ("pan", "lift", "elbow", "wflex", "wroll", "grip")


def load_targets(path: Path, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (targets, recorded_states, recorded_commands) for the person-driven stretch of the episode."""
    z = np.load(path)
    states, actions, human = z["states"].astype(np.float32), z["actions"].astype(np.float32), z["human"].astype(bool)
    if not human.any():
        raise SystemExit("This episode has no person-driven ticks to replay.")
    t0, t1 = int(np.argmax(human)), int(len(human) - np.argmax(human[::-1]))     # first and one-past-last human tick
    nxt = np.concatenate((states[1:], states[-1:]))                              # measured position at the next tick
    targets = (nxt if kind == "measured" else actions)[t0:t1]
    return targets, states[t0:t1], actions[t0:t1]


def planned_spot(path: Path) -> str:
    """Where the cube was for this episode, from the session's table record (if it has one)."""
    record = path.parent / "table_objects.jsonl"
    if not record.exists():
        return "unknown (no table record in this session)"
    episode = int(np.load(path)["episode_id"])
    for line in record.read_text().splitlines():
        row = json.loads(line)
        if row.get("episode_id") == episode and row.get("planned"):
            p = row["planned"]
            return f"{p['name']} (centre {p['centre_mm'][0]:.0f}, {p['centre_mm'][1]:.0f} mm)"
    return "unknown"


def glide(rig: SO101Rig, target_q: np.ndarray, keys: RawKeyboard, speed_dps: float = 40.0) -> bool:
    """Ease the follower to target_q. Returns False if a key stopped it."""
    start = rig.read_follower()
    ramp = CosineSyncRamp(start, target_q, speed_dps=speed_dps, max_dur_s=6.0, already_aligned_deg=0.5)
    t_begin = time.perf_counter()
    while True:
        tick = time.perf_counter()
        elapsed = tick - t_begin
        if keys.poll_keys():
            return False
        rig.send_follower(ramp.waypoint(elapsed), rig.read_follower())
        if ramp.is_ramp_done(elapsed):
            return True
        time.sleep(max(0.0, 1.0 / HZ - (time.perf_counter() - tick)))


def wait_for_enter(keys: RawKeyboard, prompt: str) -> bool:
    """True on Enter or space, False on q."""
    print(prompt, flush=True)
    while True:
        for ch in keys.poll_keys():
            if ch in ("\n", "\r", " "):
                return True
            if ch in ("q", "Q"):
                return False
        time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("episode", type=Path, help="a recorded episode file, e.g. results/sessions/<session>/ep_0001_y1.npz")
    ap.add_argument("--targets", choices=["measured", "command"], required=True)
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent; do not connect to the arm")
    args = ap.parse_args()

    targets, rec_states, rec_cmds = load_targets(args.episode, args.targets)
    n = len(targets)
    held = rec_cmds[:, GRIPPER_IDX] < rec_states[:, GRIPPER_IDX] - 3.0          # the person was squeezing the cube
    print(f"Episode {args.episode.name}: {n} ticks ({n / HZ:.1f} s) | replaying the {args.targets} targets")
    print(f"Cube was at: {planned_spot(args.episode)}")
    if held.any():
        print(f"While holding ({int(held.sum())} ticks): gripper target {np.median(targets[held, GRIPPER_IDX]):.1f} deg | "
              f"recorded command {np.median(rec_cmds[held, GRIPPER_IDX]):.1f} | recorded measured {np.median(rec_states[held, GRIPPER_IDX]):.1f}")
    print(f"Largest target change in one tick: {np.abs(np.diff(targets, axis=0)).max():.1f} deg (the rig clamps a step at 15)")
    if args.dry_run:
        return

    rig = SO101Rig(RigConfig())
    log_q, log_load, log_cmd = [], [], []
    stopped = False
    try:
        rig.connect()
        rig.enable_follower_safe()
        with RawKeyboard() as keys:
            if not wait_for_enter(keys, "Clear the table. ENTER = glide to the demonstration's first pose, q = quit"):
                return
            if not glide(rig, rec_states[0], keys):
                print("Glide stopped by a key. Holding.")
                return
            if not wait_for_enter(keys, "Place the cube at the spot above, turned as in the demonstration. ENTER = replay, q = quit"):
                return
            keys.poll_keys()
            t_next = time.perf_counter()
            for t in range(n):
                if keys.poll_keys():
                    stopped = True
                    print(f"Stopped by a key at tick {t}. Holding.")
                    break
                present = rig.read_follower()
                cmd = rig.send_follower(targets[t], present)
                loads, _ = rig.read_follower_effort()
                log_q.append(present); log_cmd.append(cmd); log_load.append(loads)
                t_next += 1.0 / HZ
                time.sleep(max(0.0, t_next - time.perf_counter()))
            if not stopped:
                print("Replay finished. Holding the last pose.")
            wait_for_enter(keys, "Look at the result. ENTER or q = finish (the arm keeps holding)")
    finally:
        print("Arm:", rig.shutdown(release_torque=False))

    if not log_q:
        return
    q, loads = np.array(log_q), np.array(log_load)
    m = len(q)
    dev = np.abs(q - rec_states[:m])
    print("\nReplay against the recording (measured positions, degrees)")
    print("  joint      median dev   worst dev")
    for i, name in enumerate(JOINTS):
        print(f"  {name:<8} {np.median(dev[:, i]):>10.2f} {dev[:, i].max():>11.2f}")
    h = held[:m]
    if h.any():
        print(f"While the person had been holding: gripper measured {np.median(q[h, GRIPPER_IDX]):.1f} deg now, "
              f"{np.median(rec_states[:m][h, GRIPPER_IDX]):.1f} in the recording | gripper load {np.nanmedian(np.abs(loads[h, GRIPPER_IDX])):.0f}% now")
    out = REPO / "results" / "replays"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{args.episode.parent.name}_{args.episode.stem}_{args.targets}_{time.strftime('%H%M%S')}.npz"
    np.savez_compressed(dest, measured=q, sent=np.array(log_cmd), loads_pct=loads, targets=targets[:m],
                        recorded_states=rec_states[:m], recorded_commands=rec_cmds[:m], stopped=stopped)
    print(f"Saved {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
