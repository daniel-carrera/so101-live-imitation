#!/usr/bin/env python3
"""Bench tests that show how one STS3215 protects itself. Run them on a servo that is OFF the arm.

These answer the questions the 30 Dec 2026 failure left open. Until they have been run, nothing in the
live script relies on the servo protecting itself.

    python scripts/servo_bench.py registers            # read only: every protection setting
    python scripts/servo_bench.py goal-clamp           # Q1: is a goal outside the limits clamped, and is the register rewritten?
    python scripts/servo_bench.py outside              # Q2: a servo that sits outside its limits and is told to stay: does it drive?
    python scripts/servo_bench.py stall --ceiling 900  # Q3: horn BLOCKED. Does the overload cut-out trip, and after how long?
    python scripts/servo_bench.py stall --ceiling 600  # Q4: the same under a 60% ceiling: does it ever trip?

Add --motor NAME for a servo other than the elbow (default elbow_flex = id 3).

What each test does to the servo:
  registers   nothing.
  goal-clamp  horn FREE. Moves up to about 40 deg at 20% torque. Nothing saved is changed.
  outside     horn FREE. Narrows the servo's saved upper limit for a few seconds so that the servo sits outside it,
              then puts the limit back. If power is lost mid-test the narrowed limit stays: run `outside` again or
              re-write the calibration. The live script's startup check would refuse the servo until then.
  stall       horn BLOCKED (vice or a stop, not a hand: it can push 30 kg-cm). Pushes for at most --seconds
              (default 6), then lets go. Stops early above 60 C. Wait a minute between runs.

Every test ends with the servo limp, and writes a CSV under results/servo_bench/.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elbow_test import FOLLOWER_PORT, IDS, MA_PER_UNIT, TICKS_PER_DEG, OneMotor, signed
from live_imitation.servo_checks import PROTECTION_REGISTERS, TempFilter

OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "servo_bench"
OTHER = ("Operating_Mode", "Min_Position_Limit", "Max_Position_Limit", "Homing_Offset", "Unloading_Condition",
         "LED_Alarm_Condition", "Max_Temperature_Limit", "Min_Voltage_Limit", "Max_Voltage_Limit",
         "P_Coefficient", "I_Coefficient", "D_Coefficient", "Present_Voltage", "Present_Temperature", "Status")
MAX_TEMP_C = 60


def snapshot(motor: OneMotor) -> dict[str, float]:
    pos, current, load = motor.sample()
    return {"pos": pos, "goal": motor.read("Goal_Position"), "current_ma": current, "load_pct": load,
            "status": motor.read("Status"), "torque_on": motor.read("Torque_Enable"),
            "temp_c": motor.read("Present_Temperature"), "fault": motor.fault}


class Log:
    def __init__(self, motor: OneMotor, test: str):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.path = OUT_DIR / f"{motor.name}_{test}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self._file = self.path.open("w", newline="")
        self._out, self._t0, self.rows = None, time.perf_counter(), []

    def row(self, motor: OneMotor, note: str = "") -> dict:
        r = {"t_s": round(time.perf_counter() - self._t0, 3), **snapshot(motor), "note": note}
        if self._out is None:
            self._out = csv.DictWriter(self._file, fieldnames=list(r))
            self._out.writeheader()
        self._out.writerow(r)
        self._file.flush()
        self.rows.append(r)
        return r

    def close(self) -> None:
        self._file.close()
        print(f"Log: {self.path}")


def limp(motor: OneMotor, torque_limit: int | None = None) -> None:
    try:
        motor.write("Torque_Enable", 0)
        motor.write("Lock", 0)
        if torque_limit is not None:
            motor.write("Torque_Limit", torque_limit)
    except Exception as err:
        print(f"Could not switch the servo off ({type(err).__name__}): UNPLUG IT.")


def registers(motor: OneMotor) -> None:
    print(f"{motor.name} (id {IDS[motor.name]})")
    for name in PROTECTION_REGISTERS + OTHER:
        try:
            print(f"  {name:30s} {motor.read(name)}")
        except Exception as err:
            print(f"  {name:30s} not readable ({type(err).__name__})")
    print("Stock values, from a third-party register reference (not checked on this servo):")
    print("  Overload_Torque 80, Protection_Time 200, Protective_Torque 20")


def goal_clamp(motor: OneMotor) -> None:
    """Q1. Write a goal 20 deg past the upper limit. What does the goal register say, and where does the servo go?"""
    high = motor.read("Max_Position_Limit")
    start, _, _ = motor.sample()
    if not high - 40 * TICKS_PER_DEG <= start <= high:
        sys.exit(f"Turn the horn to within 40 deg below the upper limit first (limit {high}, now {start}).")
    wanted = min(4095, round(high + 20 * TICKS_PER_DEG))
    old_limit = motor.read("Torque_Limit")
    log = Log(motor, "goal_clamp")
    try:
        motor.write("Goal_Position", start)
        motor.write("Torque_Limit", 200)
        log.row(motor, "torque off, goal = present")
        motor.write("Goal_Position", wanted)
        off = log.row(motor, f"torque off, wrote goal {wanted}")
        motor.write("Goal_Position", start)
        motor.write("Torque_Enable", 1)
        motor.write("Goal_Position", wanted)
        on = log.row(motor, f"torque on, wrote goal {wanted}")
        for _ in range(60):
            time.sleep(0.05)
            last = log.row(motor, "moving")
    finally:
        limp(motor, old_limit)
        log.close()
    print(f"Upper limit {high}. Wrote goal {wanted} ({(wanted - high) / TICKS_PER_DEG:.0f} deg past it).")
    print(f"  goal register reads back: {off['goal']} with torque off, {on['goal']} with torque on")
    print(f"  servo went from {start} to {last['pos']}  ({(last['pos'] - high) / TICKS_PER_DEG:+.1f} deg from the limit)")
    print("  -> rewritten to the limit" if on["goal"] == high else "  -> register keeps what was written" if on["goal"] == wanted else "  -> something else: read the log")
    print("  -> the servo stopped at the limit" if abs(last["pos"] - high) < 3 * TICKS_PER_DEG else "  -> the servo went PAST the limit" if last["pos"] > high else "  -> the servo did not reach the limit")


def outside(motor: OneMotor) -> None:
    """Q2. The 30 Dec situation at 15% torque on a free horn: outside the limits, told to stay. Does it drive back in?"""
    low, high = motor.read("Min_Position_Limit"), motor.read("Max_Position_Limit")
    start, _, _ = motor.sample()
    narrowed = round(start - 30 * TICKS_PER_DEG)
    if narrowed <= low + 10 * TICKS_PER_DEG:
        sys.exit(f"Turn the horn at least 40 deg above the lower limit first (limits {low}-{high}, now {start}).")
    old_limit = motor.read("Torque_Limit")
    log = Log(motor, "outside")
    try:
        motor.bus.disable_torque(motor.name)                 # unlocks the saved settings
        motor.write("Max_Position_Limit", narrowed)
        print(f"Upper limit narrowed from {high} to {narrowed}: the servo now sits 30 deg outside it.")
        motor.write("Goal_Position", start)
        log.row(motor, "torque off, goal = present (outside the limit)")
        motor.write("Torque_Limit", 150)
        motor.write("Torque_Enable", 1)
        first = log.row(motor, "torque on")
        for _ in range(60):
            time.sleep(0.05)
            last = log.row(motor, "holding")
    finally:
        try:
            motor.bus.disable_torque(motor.name)
            motor.write("Max_Position_Limit", high)
            back = motor.read("Max_Position_Limit")
            print(f"Upper limit put back: {back}" + ("" if back == high else f"  <-- NOT {high}: FIX BEFORE USE"))
            motor.write("Torque_Limit", old_limit)
        except Exception as err:
            print(f"Could not put the limit back ({type(err).__name__}). It is still {narrowed}; it must be {high}.")
        log.close()
    moved = (last["pos"] - start) / TICKS_PER_DEG
    peak = max(abs(r["load_pct"]) for r in log.rows)
    print(f"  goal register after torque on: {first['goal']}  (wrote {start}, limit {narrowed})")
    print(f"  the servo moved {moved:+.1f} deg in 3 s; peak drive {peak:.0f}%")
    print("  -> it DROVE toward the limit with no command: the 30 Dec reading is confirmed" if moved < -10
          else "  -> it stayed where it was: the 30 Dec reading is NOT what happened" if abs(moved) < 3 else "  -> unclear: read the log")


def stall(motor: OneMotor, ceiling: int, seconds: float, lead_deg: float, max_temp_c: int = MAX_TEMP_C) -> None:
    """Q3/Q4. Horn blocked, command lead_deg ahead, torque ceiling as given. Watch whether and when the drive drops."""
    now_c = sorted(motor.read("Present_Temperature") for _ in range(7))[3]
    if now_c >= max_temp_c - 3:
        sys.exit(f"Not started: the servo is at {now_c} C and the test stops at {max_temp_c} C. Let it cool first.")
    old_limit = motor.read("Torque_Limit")
    overload, fallback = motor.read("Overload_Torque"), motor.read("Protective_Torque")
    start, _, _ = motor.sample()
    low, high = motor.read("Min_Position_Limit"), motor.read("Max_Position_Limit")
    goal = round(start + lead_deg * TICKS_PER_DEG)
    # Both must be inside the servo's own window. Outside it the servo swaps in the limit as its target
    # (bench test `outside`), and the push would not be the one asked for.
    if not (low <= start <= high and low <= goal <= high):
        sys.exit(f"Not started: position {start} and goal {goal} must both be inside the servo's limits {low}-{high}. "
                 f"Use a smaller --lead, or the other direction (a negative --lead).")
    log = Log(motor, f"stall_{ceiling}")
    why, temps, now_c = f"{seconds:g} s reached", TempFilter(), now_c
    try:
        motor.write("Goal_Position", start)
        motor.write("Torque_Limit", ceiling)
        motor.write("Torque_Enable", 1)
        motor.write("Goal_Position", goal)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            r = log.row(motor)
            # The middle reading of the last second. A driven servo reports a wrong temperature about 1 read
            # in 27 (31 Dec): two wrong ones in a row, 55 and 40 C at a true 26, ended a run after 1.1 s.
            now_c = temps.add(r["t_s"], r["temp_c"]) or now_c
            if now_c >= max_temp_c:
                why = f"{max_temp_c} C reached"
                break
            if abs(r["pos"] - start) > 8 * TICKS_PER_DEG:
                why = "the horn moved 8 deg: it is not blocked"
                break
            time.sleep(0.02)
    finally:
        limp(motor, old_limit)
        log.close()
    rows = log.rows
    loads = [abs(r["load_pct"]) for r in rows]
    peak = max(loads)
    tripped = next((r for r in rows if r["fault"]), None)
    if tripped is not None:
        after = [r for r in rows if r["t_s"] > tripped["t_s"] + 0.3] or rows[-1:]
        print(f"  fault bits {tripped['fault']} (32 = overload) first seen at {tripped['t_s']:.2f} s. After it: "
              f"drive {min(abs(r['load_pct']) for r in after):.0f}-{max(abs(r['load_pct']) for r in after):.0f}%, "
              f"current {min(abs(r['current_ma']) for r in after):.0f}-{max(abs(r['current_ma']) for r in after):.0f} mA, "
              f"torque switch {sorted({r['torque_on'] for r in after})}, fault bits {sorted({r['fault'] for r in after})}")
    else:
        print("  no fault bit in any reply")
    print(f"Stopped: {why}. Ceiling {ceiling / 10:.0f}%; servo's overload level {overload}%, fallback {fallback}%.")
    print(f"  drive: peak {peak:.0f}%, at the end {loads[-1]:.0f}%   current: peak {max(abs(r['current_ma']) for r in rows):.0f} mA, "
          f"at the end {abs(rows[-1]['current_ma']):.0f} mA")
    print(f"  status at the end {rows[-1]['status']} (0 = no fault), torque switch {rows[-1]['torque_on']}, {now_c:.0f} C")
    if tripped is not None:
        print(f"  -> the cut-out tripped at {tripped['t_s']:.1f} s")
    elif peak < overload:
        print(f"  -> the drive peaked at {peak:.0f}%, under the overload level {overload}%: the servo was not stalled, "
              f"so this run says nothing about the cut-out")
    else:
        print(f"  -> no fault in {rows[-1]['t_s']:.1f} s at up to {peak:.0f}% drive: no cut-out at this ceiling")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["registers", "goal-clamp", "outside", "stall"])
    p.add_argument("--motor", default="elbow_flex", choices=list(IDS))
    p.add_argument("--port", default=FOLLOWER_PORT)
    p.add_argument("--ceiling", type=int, default=900, help="stall: Torque_Limit, 0-1000 (default 900)")
    p.add_argument("--seconds", type=float, default=6.0, help="stall: longest push (default 6, at most 10)")
    p.add_argument("--max-temp", type=int, default=MAX_TEMP_C, help=f"stall: stop when the servo reads this many C (default {MAX_TEMP_C})")
    p.add_argument("--lead", type=float, default=30.0, help="stall: how far ahead the command is, deg (default 30; negative pushes toward lower ticks)")
    args = p.parse_args()
    motor = OneMotor(args.motor, args.port)
    try:
        if motor.read("Operating_Mode") != 0 and args.command != "registers":
            sys.exit("The servo is not in position mode.")
        if args.command == "registers":
            registers(motor)
        elif args.command == "goal-clamp":
            goal_clamp(motor)
        elif args.command == "outside":
            outside(motor)
        else:
            stall(motor, args.ceiling, min(args.seconds, 10.0), args.lead, args.max_temp)
    finally:
        motor.close()


if __name__ == "__main__":
    main()
