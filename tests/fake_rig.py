"""Stand-ins for the arm, the cameras, the keyboard and the microphone, so the live loop can run with no hardware.

The real loop (live_imitation/runtime.py) is run unchanged: a test swaps these classes in for the real ones
and plays a script of key presses, one list of keys per 20 Hz tick. The follower trails its commands the way
a servo does; the leader moves only when the script says the person is driving it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from live_imitation.robot import relative_clamp

START_Q = np.array([0.0, -90.0, 90.0, 60.0, 0.0, 20.0], dtype=np.float32)


@dataclass
class Script:
    """What the person does: keys by tick, and the ticks during which their hand moves the leader arm."""
    keys: dict[int, str]
    driving: list[tuple[int, int]] = field(default_factory=list)
    tick: int = 0

    def is_driving(self) -> bool:
        return any(a <= self.tick < b for a, b in self.driving)


class FakeRig:
    def __init__(self, script: Script, max_step_deg: float = 15.0, leader_max_step_deg: float = 15.0):
        self.script = script
        self.max_step, self.leader_max_step = max_step_deg, leader_max_step_deg
        self.follower = START_Q.copy()
        self.leader = START_Q.copy()
        self.sent: list[np.ndarray] = []          # every follower command, in order
        self.biggest_jump = 0.0                   # largest command-minus-position on any joint, in degrees
        self.shut_down = False

    def connect(self) -> None: ...
    def enable_leader_sync_safe(self) -> None: ...
    def disable_leader_torque(self) -> None: ...

    def enable_follower_safe(self) -> np.ndarray:
        return self.follower.copy()

    def read_follower(self) -> np.ndarray:
        return self.follower.copy()

    def read_leader(self) -> np.ndarray:
        if self.script.is_driving():              # the person's hand: a slow sweep on every joint
            t = self.script.tick / 20.0
            self.leader = self.leader + np.float32(0.9) * np.sin(t * np.arange(1, 7, dtype=np.float32) * 0.7).astype(np.float32)
        return self.leader.copy()

    def read_follower_effort(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(6, dtype=np.float32), np.zeros(6, dtype=np.float32)

    def send_follower(self, target_q: np.ndarray, present_q: np.ndarray) -> np.ndarray:
        cmd = relative_clamp(target_q, present_q, max_step=self.max_step)
        self.biggest_jump = max(self.biggest_jump, float(np.max(np.abs(cmd - present_q))))
        self.sent.append(np.asarray(cmd, dtype=np.float32).copy())
        self.follower = (self.follower + 0.6 * (cmd - self.follower)).astype(np.float32)   # the servo trails its goal
        return cmd

    def send_leader(self, target_q: np.ndarray, present_q: np.ndarray) -> np.ndarray:
        cmd = relative_clamp(target_q, present_q, max_step=self.leader_max_step)
        self.leader = np.asarray(cmd, dtype=np.float32).copy()
        return cmd

    def shutdown(self, release_torque: bool = False) -> str:
        self.shut_down = True
        return "torque-off" if release_torque else "holding"


class _FakeStream:
    def __init__(self) -> None:
        self._raw = np.zeros((480, 640, 3), dtype=np.uint8)

    def latest(self):
        return type("Packet", (), {"raw_bgr": self._raw})()


class FakeCameras:
    """Two 140 x 140 pictures with a bright square that follows the arm, so pictures and motion are related."""

    def __init__(self, rig: FakeRig):
        self.rig = rig
        self.front, self.wrist = _FakeStream(), _FakeStream()
        self._noise = np.random.default_rng(0).integers(0, 40, size=(2, 140, 140, 3), dtype=np.uint8)

    def start(self) -> None: ...
    def close(self) -> None: ...

    def get_pair(self) -> tuple[np.ndarray, dict]:
        pair = self._noise.copy()
        x = int(np.clip(70 + self.rig.follower[0] * 2, 10, 120))
        y = int(np.clip(70 + (self.rig.follower[1] + 90) * 2, 10, 120))
        pair[:, y:y + 14, x:x + 14] = (255, 120, 0)
        return pair, {"max_age_ms": 5.0}


class FakeKeyboard:
    """Hands the loop the script's keys. The loop asks once per tick, which is what moves the script on."""

    def __init__(self, script: Script):
        self.script = script

    def __enter__(self) -> FakeKeyboard:
        return self

    def __exit__(self, *exc) -> None: ...

    def poll_keys(self) -> list[str]:
        keys = list(self.script.keys.get(self.script.tick, ""))
        self.script.tick += 1
        return keys


class FakeMic:
    enabled, last_rms, threshold, error, device_name = False, 0.0, 0.025, None, "none"

    def __init__(self, *args, **kwargs) -> None: ...
    def start(self) -> bool: return False
    def stop(self) -> None: ...
    def arm(self, debounce_s: float | None = None) -> None: ...
    def disarm(self) -> None: ...
    def consume_trigger(self) -> bool: return False


class FakeReviewWindow:
    """Stands in for the review window: after a quarter of a second it 'confirms', having also marked the
    first five ticks the network drove."""
    reviewed: list[int] = []         # shared, so a test can read which episodes were reviewed

    def __init__(self) -> None:
        self._job, self._polls = None, 0

    def start(self) -> None:
        FakeReviewWindow.reviewed = []

    def review(self, job_id, images, human, learn, holding=None, label="", hz=20.0) -> None:
        marks = np.asarray(learn, dtype=np.uint8).copy()
        marks[np.flatnonzero(np.asarray(human) == 0)[:5]] = 1
        self._job, self._polls = {"id": job_id, "learn": marks, "seconds": 4.0}, 0

    def poll(self):
        if self._job is None:
            return None
        self._polls += 1
        if self._polls < 5:
            return None
        job, self._job = self._job, None
        FakeReviewWindow.reviewed.append(job["id"])
        return job

    def close(self) -> None: ...


class FakeViewer:
    """Keeps every banner the loop would have shown in the camera window."""

    banners: list[str] = []          # shared, so a test can read them after the session

    def __init__(self, *args, **kwargs) -> None:
        FakeViewer.banners = []

    def start(self) -> None: ...
    def close(self) -> None: ...

    def poll_keys(self) -> list[str]:
        return []

    def publish(self, pair_rgb, mode, banner: str, telemetry: str = "", third=None) -> None:
        if not FakeViewer.banners or FakeViewer.banners[-1] != banner:
            FakeViewer.banners.append(banner)
