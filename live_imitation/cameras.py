"""Gate 1: Fresh dual-camera capture for SO-101 live imitation (macOS AVFoundation).

Each USB camera runs in its own background grabber thread so the 20 Hz control loop
never blocks on OS I/O or reads stale buffered frames. Frames are center-cropped
(Decision 1.1A: 480x480 -> 140x140 RGB) and published via microsecond reference swap.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

FRONT_NAME = "HD Pro Webcam C920"
WRIST_NAME = "USB2.0_CAM1"
TEAR_BORDER_ROWS = 3   # rows at the top and bottom of the 140 px picture the tear check skips
WRIST_USB_LOCATION = "0x01140000"   # port the wrist camera is on; scripts/camera_check.py lists them


def usb_location(unique_id: str) -> str:
    """A USB camera's unique id is its USB location followed by 8 digits of vendor and product."""
    if not unique_id.startswith("0x") or len(unique_id) < 11:
        return "?"
    return f"0x{int(unique_id[2:-8], 16):08x}"


def pick_wrist(cams: list[tuple[str, str]], wrist_name: str = WRIST_NAME) -> int | None:
    """Index of the wrist camera in (name, unique id) pairs. Same name twice: the port decides."""
    matches = [i for i, (name, _) in enumerate(cams) if name == wrist_name]
    if len(matches) <= 1:
        return matches[0] if matches else None
    on_port = [i for i in matches if usb_location(cams[i][1]) == WRIST_USB_LOCATION]
    if on_port:
        return on_port[0]
    where = ", ".join(usb_location(cams[i][1]) for i in matches)
    print(f"{len(matches)} cameras are named {wrist_name} (on {where}); none is on the "
          f"wrist port {WRIST_USB_LOCATION}. Run scripts/camera_check.py, then set "
          f"WRIST_USB_LOCATION in cameras.py or pass --wrist-cam.")
    return None


@dataclass(frozen=True, slots=True)
class FramePacket:
    rgb: np.ndarray        # uint8 [140, 140, 3], RGB
    raw_bgr: np.ndarray    # uint8 [480, 640, 3], BGR (for visual crop verification)
    ts: float              # time.monotonic() immediately after cap.read()
    seq: int
    torn: bool
    frozen_run: int


def discover_macos_cameras(
    front_name: str = FRONT_NAME,
    wrist_name: str = WRIST_NAME,
) -> tuple[list[str], int | None, int | None]:
    """List macOS cameras in OpenCV AVFoundation index order (sorted by unique_id)."""
    res = subprocess.run(
        ["system_profiler", "SPCameraDataType", "-json"],
        capture_output=True, text=True, timeout=10.0, check=False,
    )
    if res.returncode != 0:
        return [], None, None
    entries = json.loads(res.stdout).get("SPCameraDataType", [])
    cams = sorted(
        [(str(e.get("_name", "?")), str(e.get("spcamera_unique-id", "")))
         for e in entries if isinstance(e, dict)],
        key=lambda item: item[1],
    )
    names = [name for name, _ in cams]
    front_idx = names.index(front_name) if front_name in names else None
    wrist_idx = pick_wrist(cams, wrist_name)
    return names, front_idx, wrist_idx


def center_square_crop(bgr: np.ndarray, size: int = 140) -> np.ndarray:
    """Decision 1.1A: Centered square crop (480x480 from 640x480) -> size x size RGB."""
    h, w = bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = bgr[y0 : y0 + side, x0 : x0 + side]
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def detect_tear(rgb: np.ndarray, prev_rgb: np.ndarray | None) -> tuple[bool, bool]:
    """Fast O(140x140) frame hygiene check returning (is_torn, is_identical)."""
    if prev_rgb is None:
        return False, False
    # Exact byte match catches frozen UVC stream buffers
    if np.array_equal(rgb, prev_rgb):
        return False, True
    # Horizontal tear check: compare adjacent row jumps against median row jump
    row_diff = np.abs(rgb[1:].astype(np.int16) - rgb[:-1].astype(np.int16)).mean(axis=(1, 2))
    # The outermost rows are left out: a scene edge at the picture's border (the table's dark
    # front edge) is a steady jump there, and a tear only matters inside the picture.
    row_diff = row_diff[TEAR_BORDER_ROWS:-TEAR_BORDER_ROWS]
    med = float(np.median(row_diff))
    mx = float(row_diff.max())
    # A clean 140x140 scene rarely has a single scanline jump > 65 while median < 12
    is_torn = (mx > 65.0) and (mx > max(med * 8.0, 45.0))
    return is_torn, False


class CameraStream:
    """Single USB camera drained continuously on a dedicated background thread."""

    def __init__(self, name: str, index: int, size: int = 140, fps: int = 30):
        self.name = name
        self.index = index
        self.size = size
        self.fps = fps

        self._cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera '{name}' at index {index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Best-effort manual exposure & WB lock (UVC/AVFoundation support varies by camera)
        self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        self._cap.set(cv2.CAP_PROP_AUTO_WB, 0)

        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"cam-{name}", daemon=True)

        self.frames_total = 0
        self.torn_count = 0
        self.frozen_events = 0
        self.read_failures = 0

    def start(self, warmup_timeout_s: float = 5.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + warmup_timeout_s
        while time.monotonic() < deadline:
            if self.latest() is not None:
                return
            time.sleep(0.01)
        raise TimeoutError(f"Camera '{self.name}' (index {self.index}) produced no frames")

    def _loop(self) -> None:
        prev_rgb: np.ndarray | None = None
        frozen_run = 0
        seq = 0
        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            ts = time.monotonic()
            if not ok or bgr is None:
                self.read_failures += 1
                time.sleep(0.002)
                continue

            rgb = center_square_crop(bgr, self.size)
            is_torn, is_identical = detect_tear(rgb, prev_rgb)
            if is_identical:
                frozen_run += 1
                if frozen_run == 3:
                    self.frozen_events += 1
            else:
                frozen_run = 0
            if is_torn:
                self.torn_count += 1
                # Discard torn frame rather than publishing garbage to the control loop
                continue

            seq += 1
            self.frames_total += 1
            prev_rgb = rgb
            pkt = FramePacket(
                rgb=rgb,
                raw_bgr=bgr,
                ts=ts,
                seq=seq,
                torn=False,
                frozen_run=frozen_run,
            )
            # Microsecond atomic reference swap (never mutates old array in place)
            with self._lock:
                self._latest = pkt

    def latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cap.release()


class DualCameraRig:
    """Manages isolated front + wrist grabber threads and returns synced pairs."""

    def __init__(self, front_index: int, wrist_index: int, size: int = 140):
        self.front = CameraStream("front", front_index, size=size)
        self.wrist = CameraStream("wrist", wrist_index, size=size)

    def start(self) -> None:
        self.front.start()
        self.wrist.start()

    def get_pair(self) -> tuple[np.ndarray, dict]:
        """Non-blocking snapshot: returns (uint8 [2, 140, 140, 3], timing_meta)."""
        now = time.monotonic()
        f = self.front.latest()
        w = self.wrist.latest()
        if f is None or w is None:
            raise RuntimeError("Cameras not ready")
        pair = np.stack((f.rgb, w.rgb), axis=0)
        front_age_ms = (now - f.ts) * 1000.0
        wrist_age_ms = (now - w.ts) * 1000.0
        skew_ms = abs(f.ts - w.ts) * 1000.0
        meta = {
            "front_age_ms": front_age_ms,
            "wrist_age_ms": wrist_age_ms,
            "max_age_ms": max(front_age_ms, wrist_age_ms),
            "skew_ms": skew_ms,
            "front_seq": f.seq,
            "wrist_seq": w.seq,
            "front_frozen": f.frozen_run,
            "wrist_frozen": w.frozen_run,
        }
        return pair, meta

    def close(self) -> None:
        self.front.close()
        self.wrist.close()
