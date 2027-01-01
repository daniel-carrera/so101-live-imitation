"""SO-101 hardware control, Active Leader Sync, 20 Hz chunk executor, and calibrated voice trigger.

Clean, zero-legacy implementation split into two explicit layers:
  1. ROBOTICS CORE (top): pure NumPy math with zero hardware I/O — relative_clamp,
     CosineSyncRamp (smooth leader-to-follower alignment trajectory), TakeoverStateMachine
     (AUTO -> SYNCING -> HUMAN 1:1 -> AUTO), and ChunkExecutor (quadratic boundary projection).
  2. HARDWARE & I/O PLUMBING (bottom): direct FeetechMotorsBus wrapper with raw-tick Goal seeding
     for BOTH follower and leader, non-blocking raw-stdin keyboard reader, and 2-second calibrated
     sounddevice voice-activity trigger.
"""

from __future__ import annotations

import glob
import json
import math
import os
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from live_imitation.contact_capture import CONTACTS_FILE
from live_imitation.servo_checks import (
    FaultWatch,
    TempFilter, StallWatch, ceiling_problems, fault_names, hold_problems, protection_registers,
    rest_pose_problems, set_elbow_cutout, startup_problems, torque_off,
)
from live_imitation.wrist_guard import guard_wrist, load_guard

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
NUM_JOINTS = len(JOINT_NAMES)
GRIPPER_IDX = 5

FOLLOWER_PORT = "/dev/tty.usbmodem5B790175951"
LEADER_PORT = "/dev/tty.usbmodem5B8E1132351"

# Weights for bleeding out the 5 Hz chunk-handoff seam mismatch
# `residual = anchor - raw[0]` across steps [t+1..t+4]: the gap between the last command sent and
# the new plan's slot 0 is added to the new plan and faded out. All zeros turns it off.
SEAM_DECAY = np.array([0.6, 0.3, 0.1, 0.0], dtype=np.float32)


# =============================================================================
# 1. ROBOTICS CORE (pure math — unit-tested offline in test_robot_core.py)
# =============================================================================


class ControlMode(str, Enum):
    AUTO = "AUTO"        # h=0: follower executes chunks, leader torque OFF
    SYNCING = "SYNCING"  # h=0: follower holds pose, leader softly glides to follower_q & holds
    HUMAN = "HUMAN"      # h=1: leader torque OFF (limp), direct 1:1 follower <- leader teleop


def relative_clamp(
    target: np.ndarray,
    present: np.ndarray,
    max_step: float = 15.0,
) -> np.ndarray:
    """Cap per-tick target jump to ±max_step from present, and bound gripper to [0, 100].

    Decision 2.2B + 2.3B: the returned `cmd_t` is BOTH written to `Goal_Position` AND
    recorded as the dataset action `a_t` during human corrections (`h=1`).
    """
    target = np.asarray(target, dtype=np.float32)
    present = np.asarray(present, dtype=np.float32)
    delta = np.clip(target - present, -max_step, max_step)
    cmd = present + delta
    cmd[GRIPPER_IDX] = float(np.clip(cmd[GRIPPER_IDX], 0.0, 100.0))
    return cmd


class CosineSyncRamp:
    """Smooth cosine ease-in/ease-out trajectory for moving the leader to match follower_q."""

    def __init__(
        self,
        start_q: np.ndarray,
        target_q: np.ndarray,
        speed_dps: float = 65.0,
        min_dur_s: float = 0.25,
        max_dur_s: float = 2.5,
        already_aligned_deg: float = 4.0,
    ):
        self.start_q = np.asarray(start_q, dtype=np.float32).copy()
        self.target_q = np.asarray(target_q, dtype=np.float32).copy()
        self.target_q[GRIPPER_IDX] = float(np.clip(self.target_q[GRIPPER_IDX], 0.0, 100.0))
        max_delta = float(np.max(np.abs(self.target_q - self.start_q)))
        if max_delta <= already_aligned_deg:
            self.duration_s = 0.0
        else:
            self.duration_s = float(np.clip(max_delta / max(speed_dps, 1.0), min_dur_s, max_dur_s))

    def waypoint(self, elapsed_s: float) -> np.ndarray:
        if self.duration_s <= 0.0 or elapsed_s >= self.duration_s:
            return self.target_q.copy()
        u = max(0.0, min(1.0, elapsed_s / self.duration_s))
        alpha = 0.5 * (1.0 - math.cos(math.pi * u))
        return (self.start_q + alpha * (self.target_q - self.start_q)).astype(np.float32)

    def is_ramp_done(self, elapsed_s: float) -> bool:
        return elapsed_s >= self.duration_s


class TakeoverStateMachine:
    """3-state Active Leader Sync controller: AUTO -> SYNCING -> HUMAN (1:1) -> AUTO."""

    def __init__(
        self,
        sync_speed_dps: float = 65.0,
        align_tol_deg: float = 5.0,
        settle_timeout_s: float = 0.75,
    ):
        self.sync_speed_dps = float(sync_speed_dps)
        self.align_tol_deg = float(align_tol_deg)
        self.settle_timeout_s = float(settle_timeout_s)

        self.mode = ControlMode.AUTO
        self.ramp: CosineSyncRamp | None = None
        self.sync_started_at = 0.0
        self.sync_ready = False
        self.hold_follower_q: np.ndarray | None = None

    def request_sync(
        self,
        follower_q: np.ndarray,
        leader_q: np.ndarray,
        now: float,
        hold_cmd_q: np.ndarray | None = None,
    ) -> None:
        fq = np.asarray(follower_q, dtype=np.float32).copy()
        # Hold the follower's last commanded goal (preserves gravity comp) while leader syncs
        # to the follower's actual physical pose `fq`.
        self.hold_follower_q = (
            np.asarray(hold_cmd_q, dtype=np.float32).copy() if hold_cmd_q is not None else fq
        )
        # The leader's arm joints go to where the follower physically is. Its gripper goes to the grip
        # the follower is being told to make: with an object in the jaws the physical position is only
        # the object's width, and handing that over would drop the squeeze the moment the person takes over.
        leader_target = fq.copy()
        leader_target[GRIPPER_IDX] = self.hold_follower_q[GRIPPER_IDX]
        self.ramp = CosineSyncRamp(
            start_q=leader_q,
            target_q=leader_target,
            speed_dps=self.sync_speed_dps,
        )
        self.sync_started_at = now
        self.sync_ready = self.ramp.duration_s == 0.0
        self.mode = ControlMode.SYNCING

    def step_sync(self, leader_q: np.ndarray, now: float) -> tuple[np.ndarray, bool]:
        """Return (leader_waypoint, became_ready_now) while in SYNCING mode."""
        if self.mode != ControlMode.SYNCING or self.ramp is None or self.hold_follower_q is None:
            raise RuntimeError("step_sync called outside SYNCING mode")
        elapsed = now - self.sync_started_at
        wp = self.ramp.waypoint(elapsed)
        err = float(np.max(np.abs(np.asarray(leader_q, dtype=np.float32) - self.ramp.target_q)))
        became_ready = False
        if not self.sync_ready and self.ramp.is_ramp_done(elapsed):
            if err <= self.align_tol_deg or elapsed >= self.ramp.duration_s + self.settle_timeout_s:
                self.sync_ready = True
                became_ready = True
        return wp, became_ready

    def enter_human(self) -> None:
        self.mode = ControlMode.HUMAN
        self.ramp = None
        self.sync_ready = False

    def exit_to_auto(self) -> None:
        self.mode = ControlMode.AUTO
        self.ramp = None
        self.sync_ready = False
        self.hold_follower_q = None

class ChunkExecutor:
    """20 Hz action-chunk executor consuming 5-step chunks predicted at 5 Hz.

    Each 5-step chunk covers [t, t+1, t+2, t+3, t+4]. Index 0 corresponds to the tick that
    elapsed during inference, so we skip index 0, project [1..4] smoothly from `anchor`,
    clamp per-step motion, score candidates by peak acceleration, and execute the 4 steps.
    """

    def __init__(self, max_step: float = 15.0, control_hz: float = 20.0):
        self.max_step = float(max_step)
        self.control_hz = float(control_hz)
        self._chunk: np.ndarray | None = None
        self._idx = 0
        self.last_cmd: np.ndarray | None = None
        self.last_vel = np.zeros(NUM_JOINTS, dtype=np.float32)
        self.last_choice = -1  # index of the candidate picked by the latest select_and_load (logging only)

    def reset(self, anchor_q: np.ndarray) -> None:
        self._chunk = None
        self._idx = 0
        self.last_cmd = np.asarray(anchor_q, dtype=np.float32).copy()
        self.last_vel = np.zeros(NUM_JOINTS, dtype=np.float32)

    def clear_chunk(self) -> None:
        """Drop queued chunk while preserving `last_cmd` (keeps gravity-comp hold on handback!)."""
        self._chunk = None
        self._idx = 0

    def steps_remaining(self) -> int:
        if self._chunk is None:
            return 0
        return max(0, len(self._chunk) - self._idx)

    def needs_chunk(self) -> bool:
        return self.steps_remaining() == 0

    def select_and_load(self, candidates: np.ndarray, anchor: np.ndarray) -> np.ndarray:
        """Select the single smoothest feasible 4-step trajectory from (K, 5, 6) candidates.

        Preserves multimodal diffusion (no averaging across candidates) and bleeds out the
        5 Hz plan-handoff mismatch `residual = anchor - raw[0]` monotonically via SEAM_DECAY
        ([0.6, 0.3, 0.1, 0.0]) with zero overshoot, zero reversal, and exact arrival at raw[4].
        """
        chunks = np.asarray(candidates, dtype=np.float32)
        if chunks.ndim == 2:
            chunks = chunks[None, :, :]
        if chunks.ndim != 3 or chunks.shape[1] != 5 or chunks.shape[2] != NUM_JOINTS:
            raise ValueError(f"Expected candidates shape (K, 5, 6), got {chunks.shape}")

        anchor = np.asarray(anchor, dtype=np.float32)
        residual = anchor[None, :] - chunks[:, 0, :]  # (K, 6)
        blended = chunks[:, 1:, :] + SEAM_DECAY[None, :, None] * residual[:, None, :]

        clamped = np.empty_like(blended)
        prev = np.broadcast_to(anchor, (chunks.shape[0], NUM_JOINTS)).copy()
        for t in range(4):
            step = np.clip(blended[:, t] - prev, -self.max_step, self.max_step)
            nxt = prev + step
            nxt[:, GRIPPER_IDX] = np.clip(nxt[:, GRIPPER_IDX], 0.0, 100.0)
            clamped[:, t] = nxt
            prev = nxt

        anchor_b = np.broadcast_to(anchor, (chunks.shape[0], 1, NUM_JOINTS))
        vel_b = np.broadcast_to(self.last_vel, (chunks.shape[0], 1, NUM_JOINTS))
        speeds = np.diff(clamped, axis=1, prepend=anchor_b) * self.control_hz
        accels = np.diff(speeds, axis=1, prepend=vel_b) * self.control_hz
        accel_limit = self.max_step * (self.control_hz**2)
        scores = np.max(np.abs(accels) / accel_limit, axis=(1, 2))
        unclamped_ok = np.all(np.abs(blended - clamped) < 1e-3, axis=(1, 2))
        eligible = np.flatnonzero(unclamped_ok & (scores <= 1.0))
        if eligible.size:
            best = int(eligible[int(np.argmin(scores[eligible]))])
        else:
            best = int(np.argmin(scores))

        self._chunk = clamped[best].copy()
        self.last_choice = best
        self._idx = 0
        return self._chunk

    def next_target(self) -> np.ndarray:
        if self._chunk is None or self._idx >= len(self._chunk):
            raise RuntimeError("ChunkExecutor has no queued steps — call select_and_load() first")
        tgt = self._chunk[self._idx]
        self._idx += 1
        return tgt

    def record_commanded(self, cmd_q: np.ndarray) -> None:
        cmd_q = np.asarray(cmd_q, dtype=np.float32)
        if self.last_cmd is not None:
            self.last_vel = (cmd_q - self.last_cmd) * self.control_hz
        self.last_cmd = cmd_q.copy()


# =============================================================================
# 2. HARDWARE & OPERATOR I/O PLUMBING
# =============================================================================


@dataclass
class RigConfig:
    follower_port: str = FOLLOWER_PORT
    leader_port: str = LEADER_PORT
    follower_id: str = "my_follower"
    leader_id: str = "my_leader"
    max_step_deg: float = 15.0
    follower_accel: int = 254  # STS3215 stock; 40 was used in session 225010
    rest_check: bool = True        # at startup the joints that rest on a stop must read their rest values (config/rest_pose.json)
    elbow_cutout: bool = False     # write the elbow's overload cut-out into the servo. Off until scripts/servo_bench.py confirms what it does
    hold_check_ma: float = 500.0   # first second after torque on: a joint drawing more than this just to hold still stops the start
    stall_ma: float = 700.0        # while running: a joint above this for stall_s without moving is commanded to where it is
    stall_s: float = 3.0
    elbow_torque_limit: int = 600  # the elbow servo's own ceiling, out of 1000 (1000 = none). Set at every start; a power cycle clears it
    leader_max_step_deg: float = 10.0
    leader_p_gain: int = 20
    leader_max_torque: int = 850
    leader_accel: int = 25
    num_retry: int = 3
    wrist_guard: bool = True  # keep the gripper off the arm's own column (live_imitation/wrist_guard.py)


class StallShutdown(RuntimeError):
    """A joint kept stalling, so the follower was switched off. The session ends through its normal exit path."""


class FaultShutdown(StallShutdown):
    """A servo reported a fault (overload, overheating, ...), so the follower was switched off."""


class SO101Rig:
    """Direct FeetechMotorsBus wrapper for SO-101 leader + follower.

    Safety invariants enforced by construction:
      1. Never calls `SO101Follower.connect()` (which toggles torque blindly).
      2. Before enabling torque on EITHER arm, always seeds raw `Goal_Position <- Present_Position`
         and verifies exact tick readback.
      3. Leader sync uses soft PID (`P=12`), `Max_Torque_Limit=500`, and low servo `Acceleration=20`
         so it glides smoothly and safely, and ALWAYS drops leader torque on exit or entering HUMAN.
      4. Torque is never enabled on a follower that fails `servo_checks.startup_problems`, and is cut
         again if a joint pulls hard in the first second (`hold_problems`).
      5. On shutdown both arms go limp. A servo left holding keeps driving after the program is gone:
         that burnt out the elbow on 30 Dec 2026.
    """

    def __init__(self, cfg: RigConfig | None = None):
        self.cfg = cfg or RigConfig()
        self.follower_bus = None
        self.leader_bus = None
        self._follower_torque_on = False
        self._leader_torque_on = False
        self._leader_configured = False
        self.wrist_guard = None       # set in connect() when the contact poses have been marked
        self.wrist_held_deg = 0.0     # how far the guard held the wrist back on the last command (0 = it did nothing)
        arm = JOINT_NAMES[:-1]        # the gripper squeezes things for seconds by design, and has its own limits in the servo
        self.stall_watch = StallWatch(arm, limit_ma=self.cfg.stall_ma, hold_s=self.cfg.stall_s)
        self._present_q: np.ndarray | None = None   # the follower's last read position, for the stall watch
        self._follower_cal = None
        self._stall_times: dict[str, list[float]] = {}
        self.fault_watch = FaultWatch(JOINT_NAMES)
        self.follower_fault = np.zeros(NUM_JOINTS, dtype=np.int32)            # each servo's fault byte, read 4 times a second
        self.follower_temp_c = np.full(NUM_JOINTS, np.nan, dtype=np.float32)  # middle reading of the last second
        self.temp_filter = TempFilter()
        self._health_at = 0.0

    @staticmethod
    def _load_cal(path: Path):
        from lerobot.motors import MotorCalibration

        if not path.is_file():
            raise FileNotFoundError(f"Missing calibration JSON: {path}")
        raw = json.loads(path.read_text())
        return {name: MotorCalibration(**vals) for name, vals in raw.items()}

    def connect(self) -> None:
        from lerobot.motors import Motor, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

        # An unplugged arm has no port: say which one and stop before anything is opened.
        missing = [(who, port) for who, port in (("follower", self.cfg.follower_port),
                                                 ("leader", self.cfg.leader_port))
                   if not os.path.exists(port)]
        if missing:
            for who, port in missing:
                print(f"The {who} arm is not connected: {port} is missing.")
            present = sorted(glob.glob("/dev/tty.usbmodem*"))
            print(f"Arm ports present: {', '.join(present) if present else 'none'}")
            raise SystemExit(1)

        f_cal = self._load_cal(
            HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{self.cfg.follower_id}.json"
        )
        l_cal = self._load_cal(
            HF_LEROBOT_CALIBRATION / "teleoperators" / "so_leader" / f"{self.cfg.leader_id}.json"
        )

        if self.cfg.wrist_guard:
            if CONTACTS_FILE.exists():
                # Raises if the follower has been recalibrated since the poses were marked: fix that, do not run unguarded.
                self.wrist_guard = load_guard({name: asdict(c) for name, c in f_cal.items()})
                print(f"Wrist guard on: {len(self.wrist_guard.mark_sums)} marked contact poses, {self.wrist_guard.margin:.0f} deg margin")
            else:
                print(f"[WARN] Wrist guard OFF: no marked contact poses at {CONTACTS_FILE} (scripts/capture_contacts.py)")

        def make_motors():
            return {
                name: Motor(
                    idx + 1,
                    "sts3215",
                    MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES,
                )
                for idx, name in enumerate(JOINT_NAMES)
            }

        self.follower_bus = FeetechMotorsBus(
            port=self.cfg.follower_port, motors=make_motors(), calibration=f_cal
        )
        self.leader_bus = FeetechMotorsBus(
            port=self.cfg.leader_port, motors=make_motors(), calibration=l_cal
        )
        self._follower_cal = f_cal
        self.follower_bus.connect(handshake=True)
        self.leader_bus.connect(handshake=True)

        # Start with leader torque disabled and pre-configure soft sync registers once
        # (avoids a ~300 ms UART write stall on the first Spacebar press inside the 20 Hz loop).
        self.leader_bus.disable_torque()
        self._leader_torque_on = False
        for j in JOINT_NAMES:
            self.leader_bus.write("Operating_Mode", j, 0)
            self.leader_bus.write("P_Coefficient", j, self.cfg.leader_p_gain)
            self.leader_bus.write("I_Coefficient", j, 0)
            self.leader_bus.write("D_Coefficient", j, 32)
            self.leader_bus.write("Max_Torque_Limit", j, self.cfg.leader_max_torque)
            self.leader_bus.write("Acceleration", j, self.cfg.leader_accel)
        self._leader_configured = True

    def _seed_goal_raw(self, bus) -> bool:
        """Copy raw Present_Position -> Goal_Position and confirm readback."""
        pres_raw = bus.sync_read("Present_Position", normalize=False, num_retry=self.cfg.num_retry)
        bus.sync_write("Goal_Position", pres_raw, normalize=False)
        time.sleep(0.03)
        readback = bus.sync_read("Goal_Position", normalize=False, num_retry=self.cfg.num_retry)
        return all(readback[j] == pres_raw[j] for j in JOINT_NAMES)

    def enable_follower_safe(self) -> np.ndarray:
        """Verify follower PID/gripper registers while torque-off, seed Goal <- Present, then enable torque."""
        if self.follower_bus is None:
            raise RuntimeError("Call connect() before enable_follower_safe()")

        # Nothing below may run on an arm that is not where its calibration says: see servo_checks.py.
        problems = startup_problems(self.follower_bus, self._follower_cal, JOINT_NAMES, self.cfg.num_retry)
        if problems:
            print("\nThe follower is NOT safe to power. Torque stays off.")
            for line in problems:
                print(f"  - {line}")
            raise SystemExit(1)
        if self.cfg.rest_check:
            problems = rest_pose_problems(self.read_follower(), JOINT_NAMES)
            if problems:
                print("\nThe follower does not read like an arm at rest. Torque stays off.")
                for line in problems:
                    print(f"  - {line}")
                raise SystemExit(1)
        else:
            print("[WARN] Rest-pose check skipped (--not-at-rest): a horn one tooth off would not be noticed.")

        tq = self.follower_bus.sync_read("Torque_Enable", normalize=False, num_retry=self.cfg.num_retry)
        p_g = self.follower_bus.sync_read("P_Coefficient", normalize=False, num_retry=self.cfg.num_retry)
        i_g = self.follower_bus.sync_read("I_Coefficient", normalize=False, num_retry=self.cfg.num_retry)
        d_g = self.follower_bus.sync_read("D_Coefficient", normalize=False, num_retry=self.cfg.num_retry)
        needs_cfg = any((p_g[j], i_g[j], d_g[j]) != (16, 0, 32) for j in JOINT_NAMES)
        if needs_cfg:
            if any(tq[j] != 0 for j in JOINT_NAMES):
                raise RuntimeError("Follower PID mismatch while torque is already enabled; fix with torque off.")
            for j in JOINT_NAMES:
                self.follower_bus.write("Operating_Mode", j, 0)
                self.follower_bus.write("P_Coefficient", j, 16)
                self.follower_bus.write("I_Coefficient", j, 0)
                self.follower_bus.write("D_Coefficient", j, 32)
            self.follower_bus.write("Max_Torque_Limit", "gripper", 500)
            self.follower_bus.write("Protection_Current", "gripper", 250)
            self.follower_bus.write("Overload_Torque", "gripper", 25)

        if not self._seed_goal_raw(self.follower_bus):
            raise RuntimeError("Failed to verify follower Goal_Position seed — refusing to enable torque!")

        # The elbow does the pushing in an insertion and nothing else limited how hard: its gears were damaged at
        # 1.8 A on 29 Dec. Torque_Limit is the servo's own ceiling on its drive, so it holds whatever is commanded.
        self.follower_bus.write("Torque_Limit", "elbow_flex", int(self.cfg.elbow_torque_limit), normalize=False)
        set_to = int(self.follower_bus.read("Torque_Limit", "elbow_flex", normalize=False))
        if set_to != int(self.cfg.elbow_torque_limit):
            raise RuntimeError(f"Elbow torque limit reads {set_to}, not {self.cfg.elbow_torque_limit} — refusing to enable torque!")
        print(f"Elbow torque limit: {set_to / 10:.0f}% of full drive")
        if self.cfg.elbow_cutout:
            for line in set_elbow_cutout(self.follower_bus, int(self.cfg.elbow_torque_limit)):
                print(line)
        else:
            print(f"Elbow's own protection settings (read only): {protection_registers(self.follower_bus, 'elbow_flex')}")

        # A ceiling at or under the overload level switches the servo's own cut-out off without saying so.
        problems = ceiling_problems(self.follower_bus, JOINT_NAMES, self.cfg.num_retry)
        if problems:
            print("\nThe follower's servos could not protect themselves. Torque stays off.")
            for line in problems:
                print(f"  - {line}")
            raise SystemExit(1)

        # STS3215 SRAM register (addr 41): 1 kHz internal trapezoidal motion profiler.
        for j in JOINT_NAMES:
            self.follower_bus.write("Acceleration", j, self.cfg.follower_accel)

        self.follower_bus.enable_torque()
        self._follower_torque_on = True

        # The goal is where the arm already is, so holding it should cost almost nothing. A joint that pulls hard
        # here is being driven into something (30 Dec: the elbow drew 0.9 A from the first tick). Cut it at once.
        seen = []
        for _ in range(20):
            time.sleep(0.05)
            seen.append(self.read_follower_effort(watch=False)[1])
        problems = hold_problems(np.array(seen), JOINT_NAMES, self.cfg.hold_check_ma)
        if problems:
            self.release_follower()
            print("\nTorque was switched OFF again one second after it came on:")
            for line in problems:
                print(f"  - {line}")
            raise SystemExit(1)
        return self.read_follower()

    def release_follower(self) -> list[str]:
        """Follower limp. Each servo is tried by itself, so one that no longer answers does not leave the rest on."""
        failed = []
        for j in JOINT_NAMES:
            try:
                torque_off(self.follower_bus, j)     # lands on a servo that has tripped a protection too
            except Exception:
                failed.append(j)
        self._follower_torque_on = bool(failed)
        return failed

    def enable_leader_sync_safe(self) -> None:
        """Configure gentle leader sync registers once, seed Goal <- Present, and enable leader torque."""
        if self.leader_bus is None:
            raise RuntimeError("Call connect() before enable_leader_sync_safe()")

        if not self._leader_configured:
            self.leader_bus.disable_torque()
            for j in JOINT_NAMES:
                self.leader_bus.write("Operating_Mode", j, 0)
                self.leader_bus.write("P_Coefficient", j, self.cfg.leader_p_gain)
                self.leader_bus.write("I_Coefficient", j, 0)
                self.leader_bus.write("D_Coefficient", j, 32)
                self.leader_bus.write("Max_Torque_Limit", j, self.cfg.leader_max_torque)
                self.leader_bus.write("Acceleration", j, self.cfg.leader_accel)
            self._leader_configured = True

        if not self._seed_goal_raw(self.leader_bus):
            raise RuntimeError("Failed to verify leader Goal_Position seed — refusing to enable leader torque!")

        self.leader_bus.enable_torque()
        self._leader_torque_on = True

    def disable_leader_torque(self) -> None:
        if self.leader_bus is not None and self.leader_bus.is_connected:
            self.leader_bus.disable_torque()
        self._leader_torque_on = False

    def read_follower(self) -> np.ndarray:
        pos = self.follower_bus.sync_read(
            "Present_Position", normalize=True, num_retry=self.cfg.num_retry
        )
        self._present_q = np.array([pos[j] for j in JOINT_NAMES], dtype=np.float32)
        return self._present_q

    def _watch_for_stalls(self, currents_ma: np.ndarray) -> None:
        """A joint that has pushed hard for seconds without moving is told to stay where it is, and says so."""
        if self._present_q is None:
            return
        for j in self.stall_watch.update(self._present_q, currents_ma):
            i = JOINT_NAMES.index(j)
            try:     # holding a pose sends nothing, so the goal is moved here; send_follower keeps it there while relaxed
                self.follower_bus.write("Goal_Position", j, float(self._present_q[i]), normalize=True)
            except Exception:
                pass
            print(f"\n[STALL] {j} drew over {self.cfg.stall_ma:.0f} mA for {self.cfg.stall_s:g} s without moving: "
                  f"its command is eased back for a second.", flush=True)
            # Easing the command only helps if the command was the cause. A joint that stalls again and again is
            # being driven by something else (30 Dec: the servo's own limits), so the arm is switched off.
            now = time.monotonic()
            recent = [t for t in self._stall_times.get(j, []) if now - t < 30.0] + [now]
            self._stall_times[j] = recent
            if len(recent) >= 3:
                self.release_follower()
                raise StallShutdown(f"{j} stalled {len(recent)} times in 30 s: the follower's torque has been switched off.")

    def _watch_health(self) -> None:
        """Each servo's fault byte and temperature 4 times a second. A fault switches the arm off.

        A tripped servo keeps pushing at its fallback torque until something switches it off (bench, 30 Dec), and
        the plain reads the loop makes do not show the fault, so it has to be asked for.
        """
        now = time.monotonic()
        if now - self._health_at < 0.25:
            return
        self._health_at = now
        try:
            status = self.follower_bus.sync_read("Status", normalize=False, num_retry=1)
            temp = self.follower_bus.sync_read("Present_Temperature", normalize=False, num_retry=1)
        except Exception:
            return                                   # a missed read is not a fault; the next one is 0.25 s away
        self.follower_fault = np.array([int(status[j]) for j in JOINT_NAMES], dtype=np.int32)
        middle = self.temp_filter.add(now, [float(temp[j]) for j in JOINT_NAMES])   # single reads are often wrong
        if middle is not None:
            self.follower_temp_c = middle
        confirmed = self.fault_watch.update(status)
        if confirmed:
            what = "; ".join(f"{j}: {fault_names(b)}" for j, b in confirmed.items())
            failed = self.release_follower()
            raise FaultShutdown(f"Servo fault ({what}). The follower's torque has been switched off"
                                + (f" EXCEPT {', '.join(failed)}: UNPLUG THE ARM." if failed else "."))

    def read_follower_effort(self, watch: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Passive read of STS3215 Present_Load (% torque, signed) & Present_Current (mA).

        Never raises into the control loop; returns NaNs if a transient UART glitch occurs.
        Every read also feeds the stall watch, so call it on every tick the follower has torque.
        """
        try:
            raw_load = self.follower_bus.sync_read(
                "Present_Load", normalize=False, num_retry=1
            )
            raw_curr = self.follower_bus.sync_read(
                "Present_Current", normalize=False, num_retry=1
            )
            # lerobot already decodes STS3215 bit-10 sign-magnitude for Present_Load into [-1000, +1000] (0.1% units).
            loads = np.array([float(raw_load[j]) * 0.1 for j in JOINT_NAMES], dtype=np.float32)
            currents = np.array(
                [(raw_curr[j] & 0x7FFF) * 6.5 for j in JOINT_NAMES],
                dtype=np.float32,
            )
        except Exception:
            nan6 = np.full(NUM_JOINTS, np.nan, dtype=np.float32)
            return nan6, nan6
        if watch:
            self._watch_for_stalls(currents)     # outside the try: a stall shutdown must reach the loop
            self._watch_health()
        return loads, currents

    def read_leader(self) -> np.ndarray:
        pos = self.leader_bus.sync_read(
            "Present_Position", normalize=True, num_retry=self.cfg.num_retry
        )
        return np.array([pos[j] for j in JOINT_NAMES], dtype=np.float32)

    def send_follower(self, target_q: np.ndarray, present_q: np.ndarray) -> np.ndarray:
        """Clamp target against present_q, hold the wrist off the column, write follower Goal_Position, and return sent cmd_t."""
        cmd_q = relative_clamp(target_q, present_q, max_step=self.cfg.max_step_deg)
        if self.wrist_guard is not None:
            cmd_q, self.wrist_held_deg = guard_wrist(cmd_q, present_q, self.wrist_guard, self.cfg.max_step_deg)
        relaxed = self.stall_watch.relaxed()
        if relaxed.any():                       # a stalled joint is sent where it is, so it stops pushing
            cmd_q = np.array(cmd_q, dtype=np.float32)
            cmd_q[:len(relaxed)][relaxed] = np.asarray(present_q, dtype=np.float32)[:len(relaxed)][relaxed]
        goal_dict = {j: float(cmd_q[i]) for i, j in enumerate(JOINT_NAMES)}
        self.follower_bus.sync_write("Goal_Position", goal_dict, normalize=True)
        return cmd_q

    def send_leader(self, target_q: np.ndarray, present_q: np.ndarray) -> np.ndarray:
        """Clamp leader sync waypoint gently against present_q and write leader Goal_Position."""
        cmd_q = relative_clamp(target_q, present_q, max_step=self.cfg.leader_max_step_deg)
        goal_dict = {j: float(cmd_q[i]) for i, j in enumerate(JOINT_NAMES)}
        self.leader_bus.sync_write("Goal_Position", goal_dict, normalize=True)
        return cmd_q

    def shutdown(self, release_torque: bool = True) -> str:
        """Both arms limp, then disconnected. Safe to call twice, and with an arm that no longer answers.

        The follower is NOT left holding: a servo keeps driving at its last goal after the program has gone,
        with nothing watching it. `release_torque=False` (old test scripts only) keeps the old behaviour.
        """
        status = "untouched"
        leader, follower = self.leader_bus, self.follower_bus
        if leader is not None and leader.is_connected:
            for j in JOINT_NAMES:
                try:
                    torque_off(leader, j)
                except Exception:
                    pass
            self._leader_torque_on = False
            try:
                leader.disconnect(disable_torque=False)
            except Exception:
                pass
        if follower is not None and follower.is_connected:
            if release_torque:
                failed = self.release_follower()
                status = "torque-off" if not failed else f"torque-off EXCEPT {', '.join(failed)} (no answer): UNPLUG THE ARM"
                if failed:
                    print(f"\n[WARN] Could not switch off: {', '.join(failed)}. Unplug the follower's power.")
            elif self._follower_torque_on and self._seed_goal_raw(follower):
                status = "seeded-holding"
            else:
                status = "torque-unchanged"
            try:
                follower.disconnect(disable_torque=False)
            except Exception:
                pass
        return status


class RawKeyboard:
    """Non-blocking single-key terminal reader (cbreak mode, restores tty on exit)."""

    def __init__(self):
        self._fd: int | None = None
        self._old_attrs = None

    def __enter__(self) -> RawKeyboard:
        if sys.stdin.isatty():
            self._fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc) -> None:
        if self._fd is not None and self._old_attrs is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            self._fd = None

    def poll_keys(self) -> list[str]:
        if self._fd is None:
            return []
        keys: list[str] = []
        while select.select([self._fd], [], [], 0.0)[0]:
            ch = sys.stdin.read(1)
            if ch:
                keys.append(ch)
        return keys


class MicVoiceTrigger:
    """Calibrated hands-free voice trigger tuned for voiced speech ('go' / 'done').

    Rejects sharp wooden block clacks & table bumps using two acoustic filters:
      1. Spectral voice-band check: requires >= 55% of block energy inside the human
         voiced vowel band (100-1500 Hz) rather than broadband impact noise (>2 kHz).
      2. Sustain duration: requires `sustain_blocks` (default 4 x 32 ms = ~128 ms)
         consecutive voiced blocks above threshold (block clacks are ~30-70 ms).
    Uses macOS system default input (e.g. WH-1000XM4 headphones when connected) and
    waits for Bluetooth HFP profile wake-up before calibrating.
    """

    def __init__(
        self,
        threshold: float = 0.025,
        debounce_s: float = 0.65,
        sustain_blocks: int = 4,
        voice_ratio_min: float = 0.55,
        samplerate: int = 16000,
        blocksize: int = 512,
        device: int | str | None = None,
    ):
        self.threshold = float(threshold)
        self.debounce_s = float(debounce_s)
        self.sustain_blocks = int(sustain_blocks)
        self.voice_ratio_min = float(voice_ratio_min)
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.requested_device = device
        self.device_name = "unknown"

        freqs = np.fft.rfftfreq(self.blocksize, d=1.0 / self.samplerate)
        self._voice_mask = (freqs >= 100.0) & (freqs <= 1500.0)
        self._total_mask = (freqs >= 100.0) & (freqs <= 7500.0)
        self._window = np.hanning(self.blocksize).astype(np.float32)

        self._lock = threading.Lock()
        self._armed_at = float("inf")
        self._above_count = 0
        self._triggered = False
        self._recording_samples: list[tuple[float, float]] | None = None
        self.last_rms = 0.0
        self.last_voice_ratio = 0.0
        self.peak_rms = 0.0
        self._stream = None
        self.enabled = False
        self.error: str | None = None

    @staticmethod
    def _pick_input_device(sd, requested: int | str | None):
        """Use explicit device if requested, else macOS default input (headphones when connected)."""
        devices = sd.query_devices()
        if requested is not None:
            if isinstance(requested, int):
                return requested, devices[requested]["name"]
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and str(requested).lower() in d["name"].lower():
                    return idx, d["name"]
            raise ValueError(f"No input audio device matching '{requested}'")

        default_in = sd.default.device[0]
        if default_in is not None and default_in >= 0 and devices[default_in]["max_input_channels"] > 0:
            return default_in, devices[default_in]["name"]
        for kw in ("macbook", "built-in"):
            for idx, d in enumerate(devices):
                if d["max_input_channels"] > 0 and kw in d["name"].lower():
                    return idx, d["name"]
        raise RuntimeError("No audio input device available")

    def start(self) -> bool:
        try:
            import sounddevice as sd

            dev_idx, dev_name = self._pick_input_device(sd, self.requested_device)
            self.device_name = f"[{dev_idx}] {dev_name}"

            def _cb(indata, frames, time_info, status):
                mono = indata[:, 0]
                rms = float(np.sqrt(np.mean(mono * mono)))
                if len(mono) == self.blocksize:
                    spec = np.abs(np.fft.rfft(mono * self._window)) ** 2
                    total_e = float(spec[self._total_mask].sum()) + 1e-12
                    voice_ratio = float(spec[self._voice_mask].sum()) / total_e
                else:
                    voice_ratio = 1.0

                now = time.perf_counter()
                with self._lock:
                    self.last_rms = rms
                    self.last_voice_ratio = voice_ratio
                    if rms > self.peak_rms:
                        self.peak_rms = rms
                    if self._recording_samples is not None:
                        self._recording_samples.append((rms, voice_ratio))
                    if now >= self._armed_at:
                        if rms >= self.threshold and voice_ratio >= self.voice_ratio_min:
                            self._above_count += 1
                            if self._above_count >= self.sustain_blocks:
                                self._triggered = True
                                self._armed_at = float("inf")
                                self._above_count = 0
                        else:
                            self._above_count = 0

            self._stream = sd.InputStream(
                device=dev_idx,
                channels=1,
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                dtype="float32",
                callback=_cb,
            )
            self._stream.start()
            # Wait briefly for Bluetooth HFP headsets (e.g. WH-1000XM4) to switch profiles & stream live audio.
            if "macbook" not in dev_name.lower() and "built-in" not in dev_name.lower():
                print(f"Waiting for headset mic ({self.device_name}) HFP wake-up...")
                deadline = time.perf_counter() + 2.5
                while time.perf_counter() < deadline:
                    if self.peak_rms > 1e-4:
                        time.sleep(0.3)
                        break
                    time.sleep(0.05)
                self.peak_rms = 0.0
            self.enabled = True
            return True
        except Exception as exc:
            self.error = str(exc)
            self.enabled = False
            return False

    def calibrate(self, quiet_s: float = 1.5, voice_s: float = 2.5) -> dict[str, float]:
        """2-step interactive mic calibration: quiet floor vs normal spoken 'go' / 'done'."""
        if not self.enabled:
            raise RuntimeError("MicVoiceTrigger must be started before calibrate()")

        print(f"\nMic device: {self.device_name}")
        print(f"[Mic Cal 1/2] Stay quiet for {quiet_s:.1f}s (measuring baseline noise floor)...")
        with self._lock:
            self._recording_samples = []
        time.sleep(quiet_s)
        with self._lock:
            quiet_pairs = list(self._recording_samples)
            self._recording_samples = None

        quiet_vals = [r for r, _ in quiet_pairs]
        noise_p95 = float(np.percentile(quiet_vals, 95)) if quiet_vals else 0.002
        noise_max = float(max(quiet_vals)) if quiet_vals else 0.003

        if sys.stdin.isatty():
            input("[Mic Cal 2/2] Press ENTER, then say 'go ... done' at NORMAL volume...")
        else:
            print(f"[Mic Cal 2/2] Say 'go ... done' at NORMAL volume over the next {voice_s:.1f}s...")
        with self._lock:
            self._recording_samples = []
        time.sleep(voice_s)
        with self._lock:
            voice_pairs = list(self._recording_samples)
            self._recording_samples = None

        # Only consider voiced blocks (voice_ratio >= voice_ratio_min) and take the Nth-highest
        # block matching `sustain_blocks` so calibration matches the live trigger exactly!
        voiced_vals = sorted((r for r, vr in voice_pairs if vr >= self.voice_ratio_min), reverse=True)
        raw_vals = sorted((r for r, _ in voice_pairs), reverse=True)
        k = min(self.sustain_blocks - 1, max(0, len(voiced_vals) - 1))
        voice_sustain = float(voiced_vals[k]) if voiced_vals else (float(raw_vals[0]) if raw_vals else 0.02)
        if voice_sustain < max(noise_max * 2.0, 0.004):
            print(
                f"[Mic Cal WARN] Very low voiced signal ({voice_sustain:.4f} vs noise {noise_max:.4f}). "
                "Try re-running or pass --mic-device MacBook."
            )
        mid = noise_p95 + 0.35 * max(0.0, voice_sustain - noise_p95)
        chosen = max(0.006, noise_max * 2.2, mid)
        if voice_sustain > noise_max * 1.5:
            chosen = min(chosen, voice_sustain * 0.65)
        self.threshold = float(chosen)
        self.peak_rms = 0.0

        stats = {
            "device": self.device_name,
            "noise_p95": round(noise_p95, 4),
            "noise_max": round(noise_max, 4),
            "voice_sustain_rms": round(voice_sustain, 4),
            "threshold": round(self.threshold, 4),
            "sustain_blocks": self.sustain_blocks,
            "voice_ratio_min": self.voice_ratio_min,
        }
        print(
            f"[Mic Cal OK] {self.device_name} | noise_max={stats['noise_max']:.4f}, "
            f"voiced={stats['voice_sustain_rms']:.4f} -> threshold={stats['threshold']:.4f} "
            f"(100-1500Hz ratio>={self.voice_ratio_min}, sustain={self.sustain_blocks*32}ms)\n"
        )
        return stats

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self.enabled = False

    def arm(self, debounce_s: float | None = None) -> None:
        wait_s = self.debounce_s if debounce_s is None else float(debounce_s)
        with self._lock:
            self._triggered = False
            self._above_count = 0
            self._armed_at = time.perf_counter() + wait_s

    def disarm(self) -> None:
        with self._lock:
            self._triggered = False
            self._above_count = 0
            self._armed_at = float("inf")

    def consume_trigger(self) -> bool:
        with self._lock:
            fired = self._triggered
            self._triggered = False
            return fired
