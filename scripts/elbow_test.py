#!/usr/bin/env python3
"""Test one follower servo by itself: read it, or sweep it slowly and log what it draws.

Only the named motor is given torque; the others on the bus are never written to.
Nothing permanent is changed: the servo stays in position mode and only registers
that reset on a power cycle are written (goal, torque switch, torque limit).

Usage:
    python scripts/elbow_test.py status                    # read only, nothing moves
    python scripts/elbow_test.py sweep                     # forward at 10 deg/s to the limit
    python scripts/elbow_test.py sweep --dir -1 --span 40  # back by 40 degrees
    python scripts/elbow_test.py replay EPISODE.npz        # the motor's commands from a saved episode, at real speed
    python scripts/elbow_test.py spin --speed 120 --turns 4 # continuous turns, both ways. ONLY with the motor off the arm
    python scripts/elbow_test.py restore                   # back to position mode, if a spin was cut short by unplugging

A sweep stops, and lets the motor go limp, when any of these happens:
  - it reaches the span or the servo's own position limit
  - the motor falls more than --stall-deg behind the goal (it is stuck)
  - Ctrl-C, a kill, or the file results/elbow_test/STOP appears
"""

from __future__ import annotations

import argparse
import csv
import signal
import sys
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import get_address

FOLLOWER_PORT = "/dev/tty.usbmodem5B790175951"
IDS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
TICKS_PER_DEG = 4096 / 360.0
MA_PER_UNIT = 6.5
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "elbow_test"
STOP_FILE = OUT_DIR / "STOP"


def signed(value: int, sign_bit: int) -> int:
    """Feetech sign-and-magnitude: the sign is one bit, the rest is the size."""
    value = int(value)
    if value < 0:
        return value
    mask = 1 << sign_bit
    return -(value & (mask - 1)) if value & mask else value


class OneMotor:
    def __init__(self, name: str, port: str):
        self.name = name
        self.bus = FeetechMotorsBus(port=port, motors={name: Motor(IDS[name], "sts3215", MotorNormMode.DEGREES)})
        self.bus.connect(handshake=True)

    # A servo that has tripped a protection sets a fault bit in EVERY reply (32 overload, 8 over-current,
    # 4 overheat, 2 angle sensor, 1 voltage). The library raises on such a reply even though the value in it
    # is good and a write in it was carried out. Here the bits are kept in `fault` and the value is used, so a
    # tripped servo can still be read, and can still be switched off. A reply that never arrives still raises.
    fault = 0

    def _where(self, register: str) -> tuple[int, int, int]:
        motor = self.bus.motors[self.name]
        addr, length = get_address(self.bus.model_ctrl_table, motor.model, register)
        return addr, length, motor.id

    def read(self, register: str) -> int:
        addr, length, id_ = self._where(register)
        value, _, self.fault = self.bus._read(addr, length, id_, num_retry=2, raise_on_error=False,
                                              err_msg=f"read {register}")
        if not self.bus._is_comm_success(_):
            raise ConnectionError(f"No reply reading {register} from {self.name}")
        return int(self.bus._decode_sign(register, {id_: value})[id_])

    def write(self, register: str, value: int) -> None:
        addr, length, id_ = self._where(register)
        value = int(self.bus._encode_sign(register, {id_: int(value)})[id_])
        comm, self.fault = self.bus._write(addr, length, id_, value, num_retry=2, raise_on_error=False,
                                           err_msg=f"write {register}")
        if not self.bus._is_comm_success(comm):
            raise ConnectionError(f"No reply writing {register} to {self.name}")

    def sample(self) -> tuple[int, float, float]:
        """Position (ticks), current (mA, signed), load (% of full drive, signed)."""
        pos = self.read("Present_Position")
        current = signed(self.read("Present_Current"), 15) * MA_PER_UNIT
        load = signed(self.read("Present_Load"), 10) / 10.0
        return pos, current, load

    def close(self) -> None:
        self.bus.disconnect(disable_torque=False)


def status(motor: OneMotor) -> None:
    pos, current, load = motor.sample()
    lo, hi = motor.read("Min_Position_Limit"), motor.read("Max_Position_Limit")
    print(f"{motor.name} (id {IDS[motor.name]})")
    print(f"  position       {pos} ticks  ({(pos - lo) / TICKS_PER_DEG:.0f} deg above its lower limit)")
    print(f"  limits         {lo} to {hi} ticks  ({(hi - lo) / TICKS_PER_DEG:.0f} deg of travel)")
    print(f"  current, load  {current:.0f} mA, {load:.0f}%")
    print(f"  torque on      {motor.read('Torque_Enable')}")
    print(f"  operating mode {motor.read('Operating_Mode')}  (0 = position)")
    print(f"  torque limit   {motor.read('Torque_Limit')} of 1000")
    print(f"  voltage        {motor.read('Present_Voltage') / 10:.1f} V")
    print(f"  temperature    {motor.read('Present_Temperature')} C")
    print(f"  servo status   {motor.read('Status')}  (0 = no fault)")


def sweep(motor: OneMotor, direction: int, speed_deg_s: float, span_deg: float | None,
          torque_limit: int, stall_deg: float, hz: float, margin_deg: float) -> None:
    if motor.read("Operating_Mode") != 0:
        sys.exit("The servo is not in position mode; not moving it.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)

    lo = motor.read("Min_Position_Limit") + margin_deg * TICKS_PER_DEG
    hi = motor.read("Max_Position_Limit") - margin_deg * TICKS_PER_DEG
    start, _, _ = motor.sample()
    end = hi if direction > 0 else lo
    if span_deg is not None:
        end = min(hi, start + span_deg * TICKS_PER_DEG) if direction > 0 else max(lo, start - span_deg * TICKS_PER_DEG)
    if (end - start) * direction <= 0:
        sys.exit(f"Already at the limit in that direction (position {start}, limits {lo:.0f} to {hi:.0f}).")

    stop = {"why": None}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(why="stopped by signal"))

    old_limit = motor.read("Torque_Limit")
    log_path = OUT_DIR / f"{motor.name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"Sweeping {motor.name} from {start} to {end:.0f} ticks "
          f"({abs(end - start) / TICKS_PER_DEG:.0f} deg) at {speed_deg_s:g} deg/s, torque limit {torque_limit}/1000")
    print(f"Log: {log_path}", flush=True)

    goal = float(start)
    step = direction * speed_deg_s * TICKS_PER_DEG / hz
    peak_ma = 0.0
    try:
        motor.write("Goal_Position", start)        # goal = where it is, so switching torque on moves nothing
        motor.write("Torque_Limit", torque_limit)
        motor.write("Torque_Enable", 1)
        with log_path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["t_s", "goal_ticks", "pos_ticks", "current_ma", "load_pct"])
            t0 = time.perf_counter()
            tick = 0
            while stop["why"] is None:
                goal += step
                if (goal - end) * direction >= 0:
                    goal, stop["why"] = end, "reached the end of the sweep"
                motor.write("Goal_Position", round(goal))
                pos, current, load = motor.sample()
                t = time.perf_counter() - t0
                out.writerow([f"{t:.3f}", round(goal), pos, f"{current:.0f}", f"{load:.1f}"])
                peak_ma = max(peak_ma, abs(current))
                behind = (goal - pos) * direction / TICKS_PER_DEG
                if behind > stall_deg:
                    stop["why"] = f"motor is {behind:.1f} deg behind the goal: stuck"
                elif STOP_FILE.exists():
                    stop["why"] = "stop file"
                if tick % int(hz) == 0:
                    print(f"  {t:5.1f}s  {(pos - start) / TICKS_PER_DEG:+7.1f} deg  "
                          f"{current:6.0f} mA  {load:5.1f}%  behind {behind:4.1f} deg", flush=True)
                tick += 1
                time.sleep(max(0.0, t0 + tick / hz - time.perf_counter()))
    finally:
        try:
            motor.write("Torque_Enable", 0)
            motor.write("Torque_Limit", old_limit)
        except Exception as err:   # unplugged mid-sweep: nothing left to switch off
            print(f"Could not switch the motor off ({type(err).__name__}); it has probably lost power.")
        STOP_FILE.unlink(missing_ok=True)
    print(f"Stopped: {stop['why']}. Motor is limp. Peak current {peak_ma:.0f} mA.", flush=True)


def replay(motor: OneMotor, episode: Path, torque_limit: int, max_ma: float, max_lead_deg: float, margin_deg: float) -> None:
    """Send this motor the commands it got in a saved episode, at the episode's 20 Hz.

    As in the live loop, the goal is never more than max_lead_deg from where the motor is.
    Stops if the current stays above max_ma for a quarter of a second: with nothing on the
    horn it should draw very little, so that much means something is blocking it.
    """
    import numpy as np

    if motor.read("Operating_Mode") != 0:
        sys.exit("The servo is not in position mode; not moving it.")
    hz = 20.0
    lo_raw, hi_raw = motor.read("Min_Position_Limit"), motor.read("Max_Position_Limit")
    mid = (lo_raw + hi_raw) / 2.0                       # lerobot's degrees: 0 at the middle of the range
    column = list(IDS).index(motor.name)
    degrees = np.load(episode)["actions"][:, column].astype(float)
    lo, hi = lo_raw + margin_deg * TICKS_PER_DEG, hi_raw - margin_deg * TICKS_PER_DEG
    goals = np.clip(degrees * 4095 / 360.0 + mid, lo, hi)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    stop = {"why": None}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(why="stopped by signal"))
    old_limit = motor.read("Torque_Limit")
    log_path = OUT_DIR / f"{motor.name}_replay_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"Replaying {motor.name} from {episode.name}: {len(goals) / hz:.0f} s, "
          f"{degrees.min():.0f} to {degrees.max():.0f} deg, torque limit {torque_limit}/1000")
    print(f"Log: {log_path}", flush=True)

    start, _, _ = motor.sample()
    glide = np.linspace(start, goals[0], max(2, int(abs(goals[0] - start) / TICKS_PER_DEG / 20.0 * hz)))  # 20 deg/s to the first pose
    lead_ticks = max_lead_deg * TICKS_PER_DEG
    peak_ma, peak_behind, over = 0.0, 0.0, 0
    try:
        motor.write("Goal_Position", start)
        motor.write("Torque_Limit", torque_limit)
        motor.write("Torque_Enable", 1)
        with log_path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["t_s", "goal_ticks", "pos_ticks", "current_ma", "load_pct"])
            pos = start
            t0 = time.perf_counter()
            for tick, wanted in enumerate(np.concatenate([glide, goals])):
                if stop["why"] is not None:
                    break
                goal = float(np.clip(wanted, pos - lead_ticks, pos + lead_ticks))
                motor.write("Goal_Position", round(goal))
                pos, current, load = motor.sample()
                t = time.perf_counter() - t0
                out.writerow([f"{t:.3f}", round(goal), pos, f"{current:.0f}", f"{load:.1f}"])
                peak_ma = max(peak_ma, abs(current))
                peak_behind = max(peak_behind, abs(goal - pos) / TICKS_PER_DEG)
                over = over + 1 if abs(current) > max_ma else 0
                if over >= 5:
                    stop["why"] = f"current above {max_ma:.0f} mA for a quarter of a second"
                elif STOP_FILE.exists():
                    stop["why"] = "stop file"
                if tick % 40 == 0:
                    print(f"  {t:5.1f}s  {(pos - mid) * 360 / 4095:+6.1f} deg  {current:6.0f} mA  {load:5.1f}%", flush=True)
                time.sleep(max(0.0, t0 + (tick + 1) / hz - time.perf_counter()))
            else:
                stop["why"] = "end of the episode"
    finally:
        try:
            motor.write("Torque_Enable", 0)
            motor.write("Torque_Limit", old_limit)
        except Exception as err:
            print(f"Could not switch the motor off ({type(err).__name__}); it has probably lost power.")
        STOP_FILE.unlink(missing_ok=True)
    print(f"Stopped: {stop['why']}. Motor is limp. Peak current {peak_ma:.0f} mA, "
          f"furthest behind the goal {peak_behind:.1f} deg.", flush=True)


def restore(motor: OneMotor) -> None:
    """Put the servo back in position mode, torque off. Safe to run at any time."""
    motor.bus.disable_torque(motor.name)                # also opens the lock on saved settings
    motor.write("Goal_Velocity", 0)
    motor.write("Operating_Mode", 0)
    print(f"{motor.name}: operating mode {motor.read('Operating_Mode')} (0 = position), torque off.")


def spin(motor: OneMotor, speed_deg_s: float, turns: float, torque_limit: int, max_ma: float) -> None:
    """Continuous turns one way, then the other, then back to where it started.

    Needs wheel mode, which is a SAVED setting: it is put back at the end, but if power is
    pulled mid-spin the servo stays in wheel mode until `restore` is run.
    """
    hz = 50.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STOP_FILE.unlink(missing_ok=True)
    stop = {"why": None}
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.update(why="stopped by signal"))
    old_limit = motor.read("Torque_Limit")
    start, _, _ = motor.sample()
    log_path = OUT_DIR / f"{motor.name}_spin_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"Spinning {motor.name}: {turns:g} turns each way at {speed_deg_s:g} deg/s, torque limit {torque_limit}/1000")
    print(f"Log: {log_path}", flush=True)
    steps_s = speed_deg_s * TICKS_PER_DEG
    peak_ma = 0.0
    try:
        motor.bus.disable_torque(motor.name)
        motor.write("Operating_Mode", 1)
        motor.write("Goal_Velocity", 0)
        motor.write("Torque_Limit", torque_limit)
        motor.write("Torque_Enable", 1)
        with log_path.open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["t_s", "phase", "pos_ticks", "velocity_deg_s", "current_ma", "load_pct"])
            t0 = time.perf_counter()
            tick = 0
            for phase, direction in (("forward", 1), ("back", -1), ("return", 1)):
                if stop["why"] is not None:
                    break
                creeping = phase == "return"
                motor.write("Goal_Velocity", round(direction * (steps_s if not creeping else min(steps_s, 20 * TICKS_PER_DEG))))
                travelled, last, over, slow = 0.0, None, 0, 0
                while stop["why"] is None:
                    pos, current, load = motor.sample()
                    vel = signed(motor.read("Present_Velocity"), 15) / TICKS_PER_DEG
                    t = time.perf_counter() - t0
                    out.writerow([f"{t:.3f}", phase, pos, f"{vel:.1f}", f"{current:.0f}", f"{load:.1f}"])
                    if last is not None:
                        travelled += abs((pos - last + 2048) % 4096 - 2048)
                    last = pos
                    peak_ma = max(peak_ma, abs(current))
                    over = over + 1 if abs(current) > max_ma else 0
                    slow = slow + 1 if abs(vel) < 0.2 * speed_deg_s and not creeping else 0
                    if over >= 12:
                        stop["why"] = f"current above {max_ma:.0f} mA for a quarter of a second"
                    elif slow >= 50:
                        stop["why"] = "motor is barely turning: blocked"
                    elif STOP_FILE.exists():
                        stop["why"] = "stop file"
                    if tick % int(hz) == 0:
                        print(f"  {t:5.1f}s  {phase:7s} {travelled / 4096:4.1f} turns  {vel:+6.0f} deg/s  "
                              f"{current:5.0f} mA  {load:5.1f}%", flush=True)
                    tick += 1
                    if creeping and abs((pos - start + 2048) % 4096 - 2048) < 3 * TICKS_PER_DEG:
                        break
                    if not creeping and travelled >= turns * 4096:
                        break
                    time.sleep(max(0.0, t0 + tick / hz - time.perf_counter()))
                motor.write("Goal_Velocity", 0)
                time.sleep(0.4)
            if stop["why"] is None:
                stop["why"] = "finished, back at the start"
    finally:
        try:
            motor.write("Goal_Velocity", 0)
            motor.bus.disable_torque(motor.name)
            motor.write("Operating_Mode", 0)
            motor.write("Torque_Limit", old_limit)
            mode = motor.read("Operating_Mode")
            print(f"Operating mode back to {mode} (0 = position).")
        except Exception as err:
            print(f"Could not put the servo back ({type(err).__name__}). It is STILL IN WHEEL MODE: "
                  f"run `python scripts/elbow_test.py restore` once it has power.")
        STOP_FILE.unlink(missing_ok=True)
    print(f"Stopped: {stop['why']}. Motor is limp. Peak current {peak_ma:.0f} mA.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["status", "sweep", "replay", "spin", "restore"])
    p.add_argument("--turns", type=float, default=2.0, help="spin: turns each way (default 2)")
    p.add_argument("episode", nargs="?", type=Path, help="replay: a saved episode (.npz)")
    p.add_argument("--max-ma", type=float, default=800.0, help="replay: stop when the current stays above this (default 800)")
    p.add_argument("--max-lead", type=float, default=15.0, help="replay: goal kept within this many deg of the motor, as live (default 15)")
    p.add_argument("--motor", default="elbow_flex", choices=list(IDS))
    p.add_argument("--port", default=FOLLOWER_PORT)
    p.add_argument("--dir", type=int, choices=[1, -1], default=1, help="+1 = forward (rising ticks), -1 = back")
    p.add_argument("--speed", type=float, default=10.0, help="deg/s (default 10)")
    p.add_argument("--span", type=float, default=None, help="deg to travel (default: to the servo's limit)")
    p.add_argument("--torque-limit", type=int, default=300, help="0-1000, share of full torque (default 300)")
    p.add_argument("--stall-deg", type=float, default=6.0, help="stop when this far behind the goal (default 6)")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--margin", type=float, default=3.0, help="deg kept clear of the servo's limits (default 3)")
    args = p.parse_args()

    motor = OneMotor(args.motor, args.port)
    try:
        if args.command == "status":
            status(motor)
        elif args.command == "restore":
            restore(motor)
        elif args.command == "spin":
            spin(motor, args.speed, args.turns, args.torque_limit, 500.0)
        elif args.command == "replay":
            if args.episode is None:
                sys.exit("replay needs an episode file")
            replay(motor, args.episode, args.torque_limit if "--torque-limit" in sys.argv else 1000,
                   args.max_ma, args.max_lead, args.margin)
        else:
            sweep(motor, args.dir, args.speed, args.span, args.torque_limit, args.stall_deg, args.hz, args.margin)
    finally:
        motor.close()


if __name__ == "__main__":
    main()
