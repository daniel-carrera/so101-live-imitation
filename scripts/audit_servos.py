#!/usr/bin/env python3
"""Read-only servo register audit, safe Goal_Position seeder, and live leader/follower comparator.

Zero dependencies on older project scripts — talks directly to Feetech STS3215 servos via
`lerobot.motors.feetech.FeetechMotorsBus` and reads standard LeRobot calibration JSONs.

Usage:
    python audit_servos.py                  # read-only audit of both arms (never touches torque)
    python audit_servos.py --seed-follower  # write Goal_Position <- Present_Position (raw ticks)
    python audit_servos.py --compare        # live leader vs follower degrees (Ctrl-C to exit)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

FOLLOWER_PORT = "/dev/tty.usbmodem5B790175951"
LEADER_PORT = "/dev/tty.usbmodem5B8E1132351"

FOLLOWER_CAL = HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / "my_follower.json"
LEADER_CAL = HF_LEROBOT_CALIBRATION / "teleoperators" / "so_leader" / "my_leader.json"

JOINTS = (
    ("shoulder_pan", 1, MotorNormMode.DEGREES),
    ("shoulder_lift", 2, MotorNormMode.DEGREES),
    ("elbow_flex", 3, MotorNormMode.DEGREES),
    ("wrist_flex", 4, MotorNormMode.DEGREES),
    ("wrist_roll", 5, MotorNormMode.DEGREES),
    ("gripper", 6, MotorNormMode.RANGE_0_100),
)

SHORT = {
    "shoulder_pan": "pan",
    "shoulder_lift": "lift",
    "elbow_flex": "elbow",
    "wrist_flex": "wflex",
    "wrist_roll": "wroll",
    "gripper": "grip",
}


def load_calibration(path: Path) -> dict[str, MotorCalibration] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text())
    return {name: MotorCalibration(**vals) for name, vals in raw.items()}


def open_bus(port: str, cal: dict[str, MotorCalibration] | None) -> FeetechMotorsBus:
    motors = {name: Motor(mid, "sts3215", mode) for name, mid, mode in JOINTS}
    bus = FeetechMotorsBus(port=port, motors=motors, calibration=cal)
    bus.connect(handshake=True)
    return bus


def audit_arm(role: str, port: str, cal_path: Path) -> list[str]:
    print(f"\n=== {role.upper()} ({port}) ===")
    cal = load_calibration(cal_path)
    if cal is None:
        print(f"  [!] Missing calibration file: {cal_path}")
    else:
        print(f"  Calibration JSON: {cal_path}")

    bus = open_bus(port, cal)
    warnings: list[str] = []
    try:
        mode = bus.sync_read("Operating_Mode", normalize=False, num_retry=3)
        p_gain = bus.sync_read("P_Coefficient", normalize=False, num_retry=3)
        i_gain = bus.sync_read("I_Coefficient", normalize=False, num_retry=3)
        d_gain = bus.sync_read("D_Coefficient", normalize=False, num_retry=3)
        torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
        pres_raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        goal_raw = bus.sync_read("Goal_Position", normalize=False, num_retry=3)
        pres_deg = bus.sync_read("Present_Position", normalize=True, num_retry=3) if cal else {}
        eeprom_cal = bus.read_calibration()

        grip_max_tq = bus.read("Max_Torque_Limit", "gripper", normalize=False, num_retry=3)
        grip_prot_i = bus.read("Protection_Current", "gripper", normalize=False, num_retry=3)
        grip_ovl_tq = bus.read("Overload_Torque", "gripper", normalize=False, num_retry=3)

        hdr = (
            f"  {'joint':<14} {'id':>2} {'mode':>4} {'P/I/D':>9} {'tq':>2} "
            f"{'pres_raw':>8} {'goal_raw':>8} {'gap':>6} {'pos':>8} {'cal':>5}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        for name, mid, _ in JOINTS:
            gap = goal_raw[name] - pres_raw[name]
            pid = f"{p_gain[name]}/{i_gain[name]}/{d_gain[name]}"
            pos_str = f"{pres_deg[name]:+7.1f}" if name in pres_deg else "    n/a"
            cal_ok = cal is not None and eeprom_cal.get(name) == cal.get(name)
            cal_str = "OK" if cal_ok else "DIFF"
            print(
                f"  {name:<14} {mid:>2} {mode[name]:>4} {pid:>9} {torque[name]:>2} "
                f"{pres_raw[name]:>8} {goal_raw[name]:>8} {gap:>+6} {pos_str:>8} {cal_str:>5}"
            )

            if mode[name] != 0:
                warnings.append(f"{role}.{name}: Operating_Mode={mode[name]} (expected 0)")
            if role == "follower" and (p_gain[name], i_gain[name], d_gain[name]) != (16, 0, 32):
                warnings.append(f"{role}.{name}: PID={pid} (expected 16/0/32)")
            if role == "follower" and abs(gap) > 50:
                warnings.append(
                    f"{role}.{name}: Goal_Position gap={gap:+d} ticks ({gap * 360 / 4096:+.1f} deg) "
                    "-- run --seed-follower before enabling torque"
                )
            if not cal_ok:
                warnings.append(f"{role}.{name}: EEPROM calibration differs from JSON")

        print(
            f"  gripper limits: Max_Torque_Limit={grip_max_tq} (std 500), "
            f"Protection_Current={grip_prot_i} (std 250), Overload_Torque={grip_ovl_tq} (std 25)"
        )
        if role == "follower" and (grip_max_tq, grip_prot_i, grip_ovl_tq) != (500, 250, 25):
            warnings.append(f"{role}.gripper: torque limits ({grip_max_tq}/{grip_prot_i}/{grip_ovl_tq}) != 500/250/25")
    finally:
        # CRITICAL: never touch torque state on a read-only audit!
        bus.disconnect(disable_torque=False)

    return warnings


def seed_follower(port: str) -> None:
    """Copy raw Present_Position -> Goal_Position on every follower servo without toggling torque."""
    bus = open_bus(port, cal=None)
    try:
        pres_raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", pres_raw, normalize=False)
        time.sleep(0.05)
        readback = bus.sync_read("Goal_Position", normalize=False, num_retry=3)
        mismatched = {j: (pres_raw[j], readback[j]) for j in pres_raw if readback[j] != pres_raw[j]}
        if mismatched:
            sys.exit(f"ERROR: Goal_Position seed mismatch: {mismatched}")
        print("Follower Goal_Position seeded to Present_Position (raw ticks) on all 6 servos.")
    finally:
        bus.disconnect(disable_torque=False)


def compare_live(follower_port: str, leader_port: str) -> None:
    f_cal = load_calibration(FOLLOWER_CAL)
    l_cal = load_calibration(LEADER_CAL)
    if f_cal is None or l_cal is None:
        sys.exit("Both follower and leader calibration JSONs must exist before running --compare.")

    f_bus = open_bus(follower_port, f_cal)
    l_bus = open_bus(leader_port, l_cal)
    print("\nLive Leader vs Follower (deg, gripper=0..100). Put both arms in the same pose.")
    print("Expect |delta| <= 4 deg on every joint and matching +/- direction. Ctrl-C to quit.\n")
    first = True
    try:
        while True:
            f_pos = f_bus.sync_read("Present_Position", normalize=True, num_retry=3)
            l_pos = l_bus.sync_read("Present_Position", normalize=True, num_retry=3)
            lines = [f"  {'joint':<14} {'leader':>8} {'follower':>9} {'delta':>8}  status"]
            for name, _, _ in JOINTS:
                d = l_pos[name] - f_pos[name]
                tag = "OK" if abs(d) <= 4.0 else "!!"
                lines.append(f"  {name:<14} {l_pos[name]:+8.1f} {f_pos[name]:+9.1f} {d:+8.1f}  {tag}")
            if not first:
                sys.stdout.write(f"\033[{len(lines)}A")
            sys.stdout.write("\n".join(lines) + "\n")
            sys.stdout.flush()
            first = False
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopped (torque untouched).")
    finally:
        l_bus.disconnect(disable_torque=False)
        f_bus.disconnect(disable_torque=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Clean SO-101 servo register audit & live comparator")
    p.add_argument("--follower-port", default=FOLLOWER_PORT)
    p.add_argument("--leader-port", default=LEADER_PORT)
    p.add_argument("--seed-follower", action="store_true", help="Seed follower Goal <- Present (raw ticks)")
    p.add_argument("--compare", action="store_true", help="Live side-by-side leader vs follower readout")
    args = p.parse_args()

    if args.seed_follower:
        seed_follower(args.follower_port)
        return

    if args.compare:
        compare_live(args.follower_port, args.leader_port)
        return

    warnings = []
    warnings.extend(audit_arm("follower", args.follower_port, FOLLOWER_CAL))
    warnings.extend(audit_arm("leader", args.leader_port, LEADER_CAL))

    print("\n=== SUMMARY ===")
    if not warnings:
        print("ALL CHECKS PASSED: servo settings, calibration, and goal gaps look clean.")
    else:
        for w in warnings:
            print(f"  [WARN] {w}")


if __name__ == "__main__":
    main()
