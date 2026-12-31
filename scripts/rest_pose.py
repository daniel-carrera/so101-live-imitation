#!/usr/bin/env python3
"""Show or record what each joint reads with the arm folded at rest (config/rest_pose.json).

The live script refuses to power an arm whose joints do not read their rest values: that is how a horn put
back one tooth off is caught. This script never switches torque on and never writes to a servo.

    python scripts/rest_pose.py                       # each joint now, against its saved rest value
    python scripts/rest_pose.py --save wrist_flex gripper   # record these joints' readings as their rest values

Before --save: the arm's zero must be KNOWN GOOD (just re-zeroed, or unchanged since a session that worked),
the arm folded at rest, and each joint being saved resting where it will rest every time:
  wrist_flex  against its mechanical stop
  gripper     fully open (so a start never begins by squeezing whatever was left in the jaws)
A joint with no repeatable rest position (wrist roll) is better left out than given a loose reference.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_servos import FOLLOWER_CAL, FOLLOWER_PORT, JOINTS, load_calibration, open_bus
from live_imitation.servo_checks import REST_POSE_FILE, startup_problems, tooth_tolerance

NAMES = tuple(name for name, _, _ in JOINTS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save", nargs="+", choices=NAMES, metavar="JOINT", help="record these joints' readings as their rest values")
    args = p.parse_args()

    cal = load_calibration(FOLLOWER_CAL)
    bus = open_bus(FOLLOWER_PORT, cal)
    try:
        problems = startup_problems(bus, cal, NAMES)
        reading = bus.sync_read("Present_Position", normalize=True, num_retry=3)
    finally:
        bus.disconnect(disable_torque=False)

    config = json.loads(REST_POSE_FILE.read_text())
    saved = config["joints"]
    print(f"{'joint':15s} {'now':>8s} {'rest':>8s} {'within':>7s}")
    for j in NAMES:
        want = saved.get(j)
        if want is None:
            print(f"{j:15s} {reading[j]:8.1f} {'-':>8s} {'-':>7s}  not checked")
        else:
            ok = abs(reading[j] - want["deg"]) <= want["tol"]
            print(f"{j:15s} {reading[j]:8.1f} {want['deg']:8.1f} {want['tol']:7.1f}  {'ok' if ok else 'OFF by %.1f' % (reading[j] - want['deg'])}")
    for line in problems:
        print(f"  [!] {line}")

    if args.save:
        if problems:
            sys.exit("Not saved: fix the problems above first. A rest value recorded from a bad zero would hide the fault.")
        for j in args.save:
            tol, unit = tooth_tolerance(j, cal)
            saved[j] = {"deg": round(float(reading[j]), 1), "tol": tol, **({"unit": unit} if unit != "deg" else {})}
            print(f"saved {j}: {saved[j]}")
        REST_POSE_FILE.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Written: {REST_POSE_FILE}")


if __name__ == "__main__":
    main()
