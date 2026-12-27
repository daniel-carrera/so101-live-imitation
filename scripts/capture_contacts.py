#!/usr/bin/env python3
"""Mark the poses where the new gripper touches the arm's own column. THE FOLLOWER GOES LIMP: support it.

    python scripts/capture_contacts.py            # add to config/wrist_guard_contacts.json
    python scripts/capture_contacts.py --fresh    # start over (the old file is kept beside it as .bak)
    python scripts/capture_contacts.py --no-mic   # SPACE only

Move the follower by hand until the gripper touches, hold it there and say a word (or tap SPACE).
  high sound = the pose was kept          low sound = the arm did not come to rest, nothing was kept
  u = take back the last pose             q = finish

Only the follower is used; the leader is never touched. A pose is kept only if the arm was still for the
last third of a second, so a noise while the arm is moving can never add one.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.contact_capture import CONTACTS_FILE, ContactLog, StillWindow
from live_imitation.robot import FOLLOWER_PORT, JOINT_NAMES, MicVoiceTrigger, RawKeyboard, SO101Rig

KEPT_SOUND = "/System/Library/Sounds/Glass.aiff"
REFUSED_SOUND = "/System/Library/Sounds/Basso.aiff"
SETTLE_S = 1.0   # after the word, how long the arm has to come to rest before the mark is refused
QUIET_S = 1.2    # the microphone ignores this long after a sound of ours, so it cannot hear itself


def play(sound: str) -> None:
    try:
        subprocess.Popen(["afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        sys.stdout.write("\a")


def open_follower(port: str):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

    cal = SO101Rig._load_cal(HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / "my_follower.json")
    motors = {
        name: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
        for i, name in enumerate(JOINT_NAMES)
    }
    bus = FeetechMotorsBus(port=port, motors=motors, calibration=cal)
    bus.connect(handshake=True)
    return bus, {name: asdict(c) for name, c in cal.items()}


def read_deg(bus) -> np.ndarray:
    pos = bus.sync_read("Present_Position", normalize=True, num_retry=3)
    return np.array([pos[j] for j in JOINT_NAMES], dtype=np.float64)


def hold_here(bus) -> bool:
    """Goal <- where the arm is (raw ticks, checked by reading back), then torque on: no joint jumps."""
    present = bus.sync_read("Present_Position", normalize=False, num_retry=3)
    bus.sync_write("Goal_Position", present, normalize=False)
    time.sleep(0.03)
    readback = bus.sync_read("Goal_Position", normalize=False, num_retry=3)
    if any(readback[j] != present[j] for j in JOINT_NAMES):
        return False
    bus.enable_torque()
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CONTACTS_FILE)
    ap.add_argument("--fresh", action="store_true", help="start over; the old file is kept beside it as .bak")
    ap.add_argument("--follower-port", default=FOLLOWER_PORT)
    ap.add_argument("--no-mic", action="store_true", help="SPACE only")
    ap.add_argument("--mic-device", default=None, help="audio input device name or index")
    ap.add_argument("--mic-thresh", type=float, default=None, help="microphone threshold (omit to calibrate)")
    ap.add_argument("--still-deg", type=float, default=1.5, help="most a joint may move in the last third of a second (default 1.5)")
    ap.add_argument("--limp-on-exit", action="store_true", help="leave the follower limp at the end instead of holding its pose")
    args = ap.parse_args()

    if args.fresh and args.out.exists():
        args.out.replace(args.out.with_suffix(".bak"))

    bus, calibration = open_follower(args.follower_port)
    log = ContactLog(args.out, JOINT_NAMES, calibration)
    print(f"{args.out}: {len(log.points)} poses so far")

    mic = MicVoiceTrigger(
        threshold=args.mic_thresh if args.mic_thresh is not None else 0.025,
        device=int(args.mic_device) if (args.mic_device and args.mic_device.isdigit()) else args.mic_device,
    )
    if not args.no_mic:
        if not mic.start():
            print(f"[WARN] no microphone ({mic.error}): SPACE only")
        elif args.mic_thresh is None:
            mic.calibrate()

    input("\nThe follower is about to go LIMP. Hold it up, then press ENTER...")
    bus.disable_torque()
    print("Limp. Touch the gripper to the column, hold still, say a word (or SPACE).  u = take back  q = finish\n")

    still = StillWindow(tol=args.still_deg)
    waiting_since: float | None = None   # a mark was asked for and the arm has not come to rest yet
    try:
        with RawKeyboard() as keys:
            mic.arm(0.3)
            done = False
            while not done:
                now = time.perf_counter()
                q = read_deg(bus)
                still.push(now, q)

                asked = mic.consume_trigger()
                for ch in keys.poll_keys():
                    if ch in ("q", "Q"):
                        done = True
                    elif ch == " ":
                        asked = True
                    elif ch in ("u", "U"):
                        gone = log.undo()
                        waiting_since = None
                        print(f"\r\033[Ktook back {np.round(gone['q_deg'], 1).tolist()}" if gone else "\r\033[Knothing to take back")
                if asked and waiting_since is None:
                    waiting_since = now

                if waiting_since is not None:
                    at_rest, too_late = still.is_still(), now - waiting_since > SETTLE_S
                    if at_rest:
                        raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
                        n = log.add(still.mean(), [raw[j] for j in JOINT_NAMES])
                        print(f"\r\033[K#{n:<3d} kept  {np.round(still.mean(), 1).tolist()}")
                        play(KEPT_SOUND)
                    elif too_late:
                        print("\r\033[K     not kept: the arm did not come to rest")
                        play(REFUSED_SOUND)
                    if at_rest or too_late:
                        waiting_since = None
                        mic.arm(QUIET_S)

                state = "wait " if waiting_since is not None else ("still" if still.is_still() else "moving")
                line = (
                    f"{len(log.points):3d} kept | {state:<6} | lift{q[1]:+5.0f} elbow{q[2]:+5.0f} wrist{q[3]:+5.0f} "
                    f"roll{q[4]:+5.0f} grip{q[5]:4.0f} | mic {mic.last_rms:.3f}"
                )
                # Never wider than the terminal: a wrapped line cannot be redrawn in place and scrolls instead.
                sys.stdout.write("\r\033[K" + line[: shutil.get_terminal_size().columns - 1])
                sys.stdout.flush()
                time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
        if args.limp_on_exit:
            arm = "limp"
        else:
            arm = "holding its pose" if hold_here(bus) else "LIMP (the goal could not be set: torque left off)"
        bus.disconnect(disable_torque=False)

    print(f"\n{len(log.points)} poses in {args.out}. Follower: {arm}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
