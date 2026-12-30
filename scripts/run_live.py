#!/usr/bin/env python3
"""Gate 3 Live Imitation Entrypoint — 100% Local on SO-101 + Apple M4 Max.

Examples:
    python scripts/run_live.py --batch-size 256
    python scripts/run_live.py --batch-size 512   # compare throughput & 50 ms timing live!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.runtime import LiveSessionConfig, run_live_session

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1] / "config" / "layouts" / "cube_6_3.json"


def main() -> None:
    p = argparse.ArgumentParser(description="Run local SO-101 Live Imitation on Apple M4 Max")
    p.add_argument("--batch-size", type=int, default=256, help="Training batch size (default 256; try 512 to compare)")
    p.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate (Stanford default 3e-4)")
    p.add_argument("--head-lr-scale", type=float, default=1.0, help="The head's learning rate as a share of --lr (1.0 = same as the planner; 0.1 = ten times slower)")
    p.add_argument("--vision", choices=["dinov2", "resnet34", "paper34"], default="dinov2",
                   help="dinov2 (default): frozen DINOv2 + head, trained on this Mac. resnet34: the paper's network, trained by the cloud learner")
    p.add_argument("--cloud", default=None, metavar="HOST:PORT", help="Where the cloud learner is (default: the LI_CLOUD environment variable)")
    p.add_argument("--lock-after", type=int, default=2, help="Successful y=1 episodes before locking mean/std (default 2)")
    p.add_argument("--hz", type=float, default=20.0, help="Control loop frequency (default 20 Hz)")
    p.add_argument("--goal-time", type=float, default=1.0, help="Ticks the arm takes to reach each of the network's targets, as the paper's --goal-time (theirs: 2; default 1 = off). Higher is smoother and lags more")
    p.add_argument("--max-step", type=float, default=15.0, help="Hard per-step follower clamp in deg (default 15.0)")
    p.add_argument("--follower-accel", type=int, default=254, help="STS3215 follower Acceleration register 0-254 (default 254 = stock; 40 was used in session 225010)")
    p.add_argument("--elbow-torque", type=int, default=600, help="The elbow servo's ceiling on its own drive, 0-1000 (default 600 = 60%%; 1000 = no ceiling)")
    p.add_argument("--not-at-rest", action="store_true", help="Skip the startup check that the arm reads like an arm folded at rest. Only when it really is somewhere else")
    p.add_argument("--sync-speed", type=float, default=65.0, help="Leader active sync speed deg/s (default 65)")
    p.add_argument("--cam-warmup", type=float, default=2.0, help="Camera autofocus warmup seconds (default 2.0)")
    p.add_argument("--mic-thresh", type=float, default=None, help="Manual mic RMS threshold (omit to calibrate)")
    p.add_argument("--mic-device", default=None, help="Audio input device name/index (default MacBook Pro Mic)")
    p.add_argument("--no-mic", action="store_true", help="Disable voice trigger (Spacebar only)")
    p.add_argument("--no-view", action="store_true", help="Disable side-by-side 140x140 network viewer window")
    p.add_argument("--front-cam", type=int, default=None, help="Override front camera index")
    p.add_argument("--wrist-cam", type=int, default=None, help="Override wrist camera index")
    p.add_argument("--third-cam", type=int, nargs="?", const=-1, default=None,
                   help="Show a third camera in the viewer and save its frames in each episode file; never fed to the network (no index: the other WowRobo camera)")
    p.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="Placement layout for the guide window (default: six practice + three test spots)")
    p.add_argument("--no-wrist-guard", action="store_true", help="Let the wrist flex into the poses marked as touching the arm's column")
    p.add_argument("--no-guide", action="store_true", help="Disable the placement guide window")
    p.add_argument("--push-view", action="store_true", help="Open a 3D window of the arm, the leader's command and the direction of the push (shown during episodes)")
    p.add_argument("--snapshot-every", type=int, default=5, help="Save the network after every N episodes, under <session>/snapshots (default 5; 0 = only at the end)")
    p.add_argument("--eval", type=Path, default=None, metavar="SESSION", help="Test a saved session's network: frozen, no takeovers, a fixed number of tries at every spot of the layout")
    p.add_argument("--home-from", type=Path, default=None, metavar="SESSION", help="Use a saved session's Home pose (press 'g' to glide there). An evaluation uses the tested session's by default")
    p.add_argument("--tries", type=int, default=5, help="Evaluation: tries per spot (default 5)")
    p.add_argument("--time-limit", type=float, default=30.0, help="Evaluation: seconds before a try is ended and judged (default 30)")
    p.add_argument("--eval-seed", type=int, default=0, help="Evaluation: the order of the tries (same seed, same order)")
    p.add_argument("--learn", choices=["human_success", "approved"], default="human_success",
                   help="What the network learns from: your driving in successful episodes (default, the baseline rule), "
                        "or 'approved': your driving plus the network's driving you approve with 'k', in any episode")
    p.add_argument("--review", action="store_true",
                   help="After each episode, replay it in a window and mark with the mouse what to learn from (uses --learn approved)")
    p.add_argument("--purpose", default=None, help="What this session is for, e.g. demos, baseline, eval (kept in the session's manifest)")
    p.add_argument("--note", default="", help="A line about this session, kept in its manifest")
    args = p.parse_args()

    mic_dev = int(args.mic_device) if (args.mic_device and args.mic_device.isdigit()) else args.mic_device
    cfg = LiveSessionConfig(
        hz=args.hz,
        batch_size=args.batch_size,
        lr=args.lr,
        head_lr_scale=args.head_lr_scale,
        vision=args.vision,
        cloud=args.cloud,
        lock_after_episodes=args.lock_after,
        max_step_deg=args.max_step,
        goal_time=args.goal_time,
        follower_accel=args.follower_accel,
        sync_speed_dps=args.sync_speed,
        cam_warmup_s=args.cam_warmup,
        mic_thresh=args.mic_thresh,
        mic_device=mic_dev,
        no_mic=args.no_mic,
        show_view=not args.no_view,
        layout_path=None if args.no_guide else args.layout,
        snapshot_every=args.snapshot_every,
        learn_rule="approved" if args.review else args.learn,
        review=args.review,
        eval_from=args.eval,
        tries_per_spot=args.tries,
        time_limit_s=args.time_limit,
        eval_seed=args.eval_seed,
        home_from=args.home_from,
        purpose=args.purpose or ("eval" if args.eval else "unspecified"),
        note=args.note,
        front_cam_idx=args.front_cam,
        wrist_cam_idx=args.wrist_cam,
        third_cam_idx=args.third_cam,
        wrist_guard=not args.no_wrist_guard,
        push_view=args.push_view, elbow_torque_limit=args.elbow_torque, rest_check=not args.not_at_rest,
    )
    run_live_session(cfg)


if __name__ == "__main__":
    main()
