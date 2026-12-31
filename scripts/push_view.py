#!/usr/bin/env python3
"""The 3D push view without the arm: replay a recorded episode, or find the port's line from a session.

    python scripts/push_view.py --fit results/sessions/20261228_183850     # writes config/push_view.json
    python scripts/push_view.py --replay results/sessions/20261228_183850/ep_0005_y1.npz
    python scripts/push_view.py --replay <episode> --from-push            # start 3 s before the push

During a live session the same view is opened by: python scripts/run_live.py --push-view
Nothing here moves the arm or opens a camera.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from live_imitation.arm_model import ArmModel, follower_calibration_path
from live_imitation.push_view import CONFIG_PATH, PushScene, fit_port, load_config, load_model


def status(text: str) -> None:
    """One line redrawn in place: clipped so it never wraps."""
    width = shutil.get_terminal_size().columns - 1
    sys.stdout.write("\r" + text[:width].ljust(min(width, 79)))
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fit", type=Path, metavar="SESSION", help="find the port's line from this session's successful episodes")
    ap.add_argument("--replay", type=Path, metavar="EPISODE", help="play one recorded episode in the view")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (default 1 = as recorded; 0 = as fast as it draws)")
    ap.add_argument("--from-push", action="store_true", help="replay: start 3 s before the elbow starts pushing")
    ap.add_argument("--save", type=Path, default=None, metavar="FILE.rrd", help="replay: write a recording file and do not open the viewer")
    args = ap.parse_args()

    cal = follower_calibration_path()
    if cal is None:
        print("No follower calibration found: joint angles are used as recorded, which shifts the arm by a few degrees.")
    model = ArmModel.load(calibration=cal)

    if args.fit is not None:
        episodes = sorted(args.fit.glob("ep_*_y1.npz"))
        if not episodes:
            raise SystemExit(f"no successful episodes (ep_*_y1.npz) in {args.fit}")
        cfg = fit_port(model, episodes)
        cfg["source"] = args.fit.name
        cfg["roll_offset_deg"] = load_config().get("roll_offset_deg", 0.0)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"Port's line from {cfg['episodes_used']} of {len(episodes)} successful episodes of {args.fit.name}:")
        print(f"  direction (level)   {cfg['axis']}")
        print(f"  gripper when seated {[round(1000 * v) for v in cfg['seated_tip_m']]} mm from the base")
        print(f"  the plug rose {cfg['travel_rise_deg_median']} deg while it travelled (0 = level; more means the port lifted)")
        print(f"Saved to {CONFIG_PATH}")
        return 0

    if args.replay is None:
        ap.print_help()
        return 1

    import rerun as rr

    with np.load(args.replay) as z:
        states, actions = z["states"], z["actions"]
        loads, currents, stamps = z["loads_pct"], z["currents_ma"], z["timestamps"]
    first = 0
    if args.from_push:
        pushing = np.flatnonzero(np.nan_to_num(currents[:, 2]) > 400.0)
        if len(pushing):
            first = max(0, int(pushing[0]) - 60)
    rr.init("push_view", spawn=args.save is None)
    if args.save is not None:
        rr.save(str(args.save))
    config = load_config()
    scene = PushScene(load_model(config, cal), config)
    scene.setup()
    t0 = time.perf_counter()
    for i in range(first, len(states)):
        t = float(stamps[i] - stamps[first])
        if args.speed > 0 and args.save is None:
            wait = t / args.speed - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
        out = scene.update(t, states[i], actions[i], loads[i], currents[i])
        where = f"{out['up_deg']:+4.0f} up/down {out['left_deg']:+4.0f} left/right" if out["forward"] else "pulling back".ljust(27)
        status(f"{t:5.1f} s  push {where}  elbow {out['elbow_a']:.2f} A")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
