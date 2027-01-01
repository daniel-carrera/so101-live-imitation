"""Checks that keep a servo from being driven into something it cannot move.

Why this exists: on 30 Dec 2026 the elbow's horn had been re-mounted, so the servo read 42 degrees
outside its calibrated range. Torque was enabled anyway, the servo drove against the arm at its
torque ceiling with no command from anyone, quitting left it holding, and it burnt out in about
four minutes. Each check here would have stopped that on its own.

  startup_problems   before torque: every joint in its range, in position mode, the servo's saved
                     zero and limits equal to the calibration file, nothing drawing current.
  rest_pose_problems before torque: the joints that rest on a stop read what they always read at rest.
                     Catches a horn put back one tooth off, which is still inside the range.
  hold_problems      the first second after torque: no joint may pull hard just to hold still.
  StallWatch         while running: a joint that draws a lot for seconds without moving.
  ceiling_problems   before torque: every joint's torque ceiling is above its overload level, or the
                     servo's own cut-out can never trip (bench, 30 Dec: 20% under 25% pushed with no fault).
  FaultWatch         while running: a servo that reports a fault in two reads running switches the arm off.
  TempFilter         the middle temperature reading of the last second: a driven servo reports a wrong one
                     about 1 time in 27 (bench, 31 Dec).
  torque_off         works on a servo that has tripped: the library raises on its replies, the write still lands.
  set_elbow_cutout   in the servo itself: it drops its own torque when overloaded, which still
                     works when the program has hung, been killed or lost its cable.

Everything takes the bus as an argument, so the tests run it against a fake one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

TICKS_PER_DEG = 4096 / 360.0
MA_PER_UNIT = 6.5
RANGE_SLACK_DEG = 3.0        # a joint resting on its end stop reads a little past the calibrated limit
REST_POSE_FILE = Path(__file__).resolve().parents[1] / "config" / "rest_pose.json"
IDLE_MA = 60.0               # with torque off a servo draws nothing; more than this means something is driving it

# The fault byte a servo sends in every reply, and keeps in its Status register, one bit per fault. Names from
# the maker's driver (scservo_sdk). Only overload has been seen here: bench runs of 30 Dec, cleared by torque off.
FAULT_BITS = {1: "supply voltage", 2: "angle sensor", 4: "overheating", 8: "over-current", 32: "overload"}


def fault_names(byte: int) -> str:
    byte = int(byte)
    names = [name for bit, name in FAULT_BITS.items() if byte & bit]
    unknown = byte & ~sum(FAULT_BITS)
    return ", ".join(names + ([f"unknown bits {unknown}"] if unknown else [])) or "none"


def write_through_fault(bus, register: str, joint: str, value: int, num_retry: int = 2) -> bool:
    """Write to a servo that may have tripped. True if it flagged a fault. Raises only when it does not answer.

    The library raises RuntimeError on a reply with a fault bit set, although the servo did carry the write out
    (bench, 30 Dec: Torque_Enable 0 landed on a servo flagging overload). No reply at all is a ConnectionError.
    """
    try:
        bus.write(register, joint, value, normalize=False, num_retry=num_retry)
    except RuntimeError:
        return True
    return False


def torque_off(bus, joint: str) -> None:
    write_through_fault(bus, "Torque_Enable", joint, 0)
    write_through_fault(bus, "Lock", joint, 0)


def ceiling_problems(bus, joints: tuple[str, ...], num_retry: int = 3) -> list[str]:
    """Joints whose torque ceiling is not above their overload level. Call after the ceilings are written."""
    def read(register: str) -> dict:
        return bus.sync_read(register, normalize=False, num_retry=num_retry)

    working, saved, overload = read("Torque_Limit"), read("Max_Torque_Limit"), read("Overload_Torque")
    problems = []
    for j in joints:
        ceiling = min(int(working[j]), int(saved[j])) / 10.0        # both are out of 1000; the overload level is in %
        if int(overload[j]) >= ceiling:
            problems.append(f"{j}: torque ceiling {ceiling:.0f}% is not above its overload level {int(overload[j])}%. "
                            f"The servo could push at its ceiling for ever without tripping its own cut-out.")
    return problems


class FaultWatch:
    """A fault counts when a joint reports it in two reads running: single garbled replies do happen."""

    def __init__(self, joints: tuple[str, ...]):
        self.joints = joints
        self._last = {j: 0 for j in joints}

    def update(self, status: dict) -> dict[str, int]:
        confirmed = {j: int(status[j]) for j in self.joints if int(status[j]) and int(status[j]) & self._last[j]}
        self._last = {j: int(status[j]) for j in self.joints}
        return confirmed


class TempFilter:
    """The middle temperature reading of the last `window_s` seconds.

    A servo whose motor is being driven reports a wrong temperature in about 1 read in 27: a valid packet,
    fault byte 0, any value from 24 to 72 C at a true 27 C, lasting about 1 ms (bench, 31 Dec 2026; none with
    the motor idle). Nearly all are too high, so with an even count the lower of the two middle readings is used.
    `add` takes one number or one per joint and returns the filtered value, or None until `min_count` readings
    are in the window.
    """

    def __init__(self, window_s: float = 1.0, min_count: int = 3):
        self.window_s, self.min_count = window_s, min_count
        self._readings: list[tuple[float, np.ndarray]] = []

    def add(self, now: float, value) -> np.ndarray | float | None:
        self._readings.append((now, np.asarray(value, dtype=np.float32)))
        self._readings = [(t, v) for t, v in self._readings if now - t <= self.window_s]
        if len(self._readings) < self.min_count:
            return None
        ordered = np.sort(np.stack([v for _, v in self._readings]), axis=0)
        middle = ordered[(len(ordered) - 1) // 2]
        return float(middle) if middle.ndim == 0 else middle


def startup_problems(bus, calibration: dict, joints: tuple[str, ...], num_retry: int = 3) -> list[str]:
    """What is wrong with the follower before torque comes on, one line each. Empty = safe to enable."""
    def read(register: str) -> dict:
        return bus.sync_read(register, normalize=False, num_retry=num_retry)

    position, mode, torque = read("Present_Position"), read("Operating_Mode"), read("Torque_Enable")
    low, high, zero, current = read("Min_Position_Limit"), read("Max_Position_Limit"), read("Homing_Offset"), read("Present_Current")
    fault = read("Status")
    slack = RANGE_SLACK_DEG * TICKS_PER_DEG
    problems = []
    for j in joints:
        cal = calibration[j]
        if not cal.range_min - slack <= position[j] <= cal.range_max + slack:
            off = (position[j] - cal.range_max if position[j] > cal.range_max else cal.range_min - position[j]) / TICKS_PER_DEG
            problems.append(f"{j} reads {position[j]} ticks, {off:.0f} deg outside its calibrated range "
                            f"{cal.range_min}-{cal.range_max}. Was its horn or servo re-mounted? Re-zero it first.")
        if mode[j] != 0:
            problems.append(f"{j} is in operating mode {mode[j]}, not position mode (0). "
                            f"Fix: python scripts/elbow_test.py restore --motor {j}")
        saved, file = (zero[j], low[j], high[j]), (cal.homing_offset, cal.range_min, cal.range_max)
        if saved != file:
            problems.append(f"{j}: the servo's saved zero and limits {saved} differ from the calibration file's {file}. "
                            f"A replaced servo needs the calibration written to it.")
        if fault[j]:
            problems.append(f"{j} reports a fault: {fault_names(fault[j])}. Unplug the arm's power for a few seconds to clear it.")
        ma = (int(current[j]) & 0x7FFF) * MA_PER_UNIT
        if torque[j] == 0 and ma > IDLE_MA:
            problems.append(f"{j} draws {ma:.0f} mA with its torque off.")
    return problems


def rest_pose_problems(position_deg, joints: tuple[str, ...], reference: dict | None = None) -> list[str]:
    """position_deg: the follower's reading, in the calibration's degrees, with the arm folded at rest."""
    if reference is None:
        reference = json.loads(REST_POSE_FILE.read_text())["joints"]
    problems = []
    for j, want in reference.items():
        got = float(position_deg[joints.index(j)])
        unit = want.get("unit", "deg")      # the gripper is read as 0-100 % open, the other joints in degrees
        if abs(got - want["deg"]) > want["tol"]:
            problems.append(f"{j} reads {got:.1f} {unit}; at rest it reads {want['deg']:.1f} (within {want['tol']:.0f}). "
                            f"If the arm is folded at rest, its zero has moved: re-zero it. "
                            f"If the arm is just not at rest, fold it, or pass --not-at-rest.")
    return problems


def tooth_tolerance(joint: str, calibration: dict) -> tuple[float, str]:
    """A tolerance that separates 'at rest' from 'one spline tooth off': 40% of a tooth, in the joint's own units."""
    tooth_deg = 360.0 / 25                                   # the STS3215 horn has 25 teeth
    if joint != "gripper":
        return round(0.4 * tooth_deg, 1), "deg"
    cal = calibration[joint]
    ticks = cal.range_max - cal.range_min                    # the gripper's 0-100 spans its calibrated range
    return round(0.4 * tooth_deg * TICKS_PER_DEG / ticks * 100, 1), "% open"


def hold_problems(currents_ma: np.ndarray, joints: tuple[str, ...], limit_ma: float) -> list[str]:
    """currents_ma: (ticks, joints) read while the arm only holds the pose it started in."""
    typical = np.nanmedian(np.abs(np.asarray(currents_ma, dtype=float)), axis=0)
    return [f"{j} draws {typical[i]:.0f} mA just holding still (limit {limit_ma:.0f}): it is pushing against something."
            for i, j in enumerate(joints) if typical[i] > limit_ma]


class StallWatch:
    """Names the joints that have drawn more than limit_ma for hold_s seconds while moving less than move_deg.

    A named joint is 'relaxed' for relax_s: the rig commands it to where it is, so it stops pushing.
    """

    def __init__(self, joints: tuple[str, ...], limit_ma: float = 700.0, hold_s: float = 3.0,
                 move_deg: float = 1.0, relax_s: float = 1.0, clock=time.monotonic):
        self.joints, self.limit_ma, self.hold_s, self.move_deg, self.relax_s = joints, limit_ma, hold_s, move_deg, relax_s
        self._clock = clock
        self._since = [None] * len(joints)      # when the joint went over the limit, and where it was then
        self._relax_until = np.zeros(len(joints))

    def update(self, position_deg: np.ndarray, currents_ma: np.ndarray) -> list[str]:
        """Feed one tick. Returns the joints that have just stalled (each is reported once per stall)."""
        now, tripped = self._clock(), []
        for i, j in enumerate(self.joints):
            ma = float(currents_ma[i])
            if np.isnan(ma):
                continue                         # a missed read says nothing either way
            if abs(ma) <= self.limit_ma:
                self._since[i] = None
                continue
            if self._since[i] is None or abs(float(position_deg[i]) - self._since[i][1]) > self.move_deg:
                self._since[i] = (now, float(position_deg[i]))     # over the limit but moving: start the clock again
            elif now - self._since[i][0] >= self.hold_s:
                self._since[i] = None
                self._relax_until[i] = now + self.relax_s
                tripped.append(j)
        return tripped

    def relaxed(self) -> np.ndarray:
        """True for each joint that is being held where it is."""
        return self._relax_until > self._clock()


PROTECTION_REGISTERS = ("Max_Torque_Limit", "Torque_Limit", "Overload_Torque", "Protective_Torque", "Protection_Time",
                        "Protection_Current", "Over_Current_Protection_Time")


def protection_registers(bus, joint: str) -> dict[str, int]:
    """Read-only: how this servo is set to protect itself."""
    return {name: int(bus.read(name, joint, normalize=False)) for name in PROTECTION_REGISTERS}


# NOT applied by default (RigConfig.elbow_cutout): what these registers do has not been confirmed on a servo yet.
# scripts/servo_bench.py is the test. Until it has been run, the program's own checks are what protect the elbow.
# The servo's own overload cut-out for the elbow. Overload_Torque must sit BELOW the torque ceiling, or a
# stall at the ceiling never reaches it (that is what let the 30 Dec stall run for minutes at a 60% ceiling).
ELBOW_CUTOUT = {"Overload_Torque": 50,       # % load that counts as overloaded
                "Protective_Torque": 20,     # % the servo falls back to once overloaded for Protection_Time
                "Protection_Current": 230}   # x 6.5 mA = 1.5 A: above this for Over_Current_Protection_Time, torque is cut


def set_elbow_cutout(bus, torque_ceiling: int, joint: str = "elbow_flex") -> list[str]:
    """Set the elbow's overload cut-out (saved in the servo). Returns lines describing what it found and did.

    Call with the servo's torque off: these are saved settings and the servo only accepts them unlocked.
    """
    if ELBOW_CUTOUT["Overload_Torque"] * 10 >= torque_ceiling:
        raise ValueError(f"The torque ceiling ({torque_ceiling / 10:.0f}%) must be above the overload level "
                         f"({ELBOW_CUTOUT['Overload_Torque']}%), or the cut-out can never trip.")
    lines = []
    found = {name: int(bus.read(name, joint, normalize=False)) for name in ELBOW_CUTOUT}
    if found != ELBOW_CUTOUT:
        bus.disable_torque(joint)            # also unlocks the saved settings
        for name, value in ELBOW_CUTOUT.items():
            bus.write(name, joint, value, normalize=False)
        now = {name: int(bus.read(name, joint, normalize=False)) for name in ELBOW_CUTOUT}
        if now != ELBOW_CUTOUT:
            raise RuntimeError(f"{joint}: overload cut-out reads {now} after writing {ELBOW_CUTOUT}.")
        lines.append(f"{joint} overload cut-out changed from {found} to {ELBOW_CUTOUT}")
    times = {name: int(bus.read(name, joint, normalize=False)) for name in ("Protection_Time", "Over_Current_Protection_Time")}
    lines.append(f"{joint} cut-out: overload {ELBOW_CUTOUT['Overload_Torque']}% -> {ELBOW_CUTOUT['Protective_Torque']}%, "
                 f"over-current {ELBOW_CUTOUT['Protection_Current'] * MA_PER_UNIT / 1000:.1f} A; servo timers {times}")
    return lines
