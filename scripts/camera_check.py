#!/usr/bin/env python3
"""Run every USB camera at once and count bad frames. Cameras only: the arm is not touched.

    python scripts/camera_check.py            # 30 seconds
    python scripts/camera_check.py --seconds 120

For each camera it prints the index OpenCV opens it by, its name, where it is plugged in
(USB location), frames per second, the longest wait between two frames, and the counts of
torn frames, frozen stretches and failed reads. One full-size picture per camera goes to
results/table/views/check_<index>.png, so a person can see which index is which view.
All cameras run together because sharing a hub is what is being tested.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from live_imitation.cameras import CameraStream

VIEWS = Path(__file__).resolve().parents[1] / "results" / "table" / "views"
SKIP = "MacBook"


def list_cameras() -> list[tuple[str, str]]:
    """(name, unique id) in the order OpenCV numbers them: sorted by unique id."""
    res = subprocess.run(["system_profiler", "SPCameraDataType", "-json"],
                         capture_output=True, text=True, timeout=10.0, check=False)
    entries = json.loads(res.stdout).get("SPCameraDataType", []) if res.returncode == 0 else []
    return sorted(((str(e.get("_name", "?")), str(e.get("spcamera_unique-id", ""))) for e in entries),
                  key=lambda item: item[1])


def usb_location(unique_id: str) -> str:
    """A USB camera's unique id is its USB location followed by 8 digits of vendor and product."""
    if not unique_id.startswith("0x") or len(unique_id) < 11:
        return "?"
    return f"0x{int(unique_id[2:-8], 16):08x}"


def main() -> int:
    p = argparse.ArgumentParser(description="Run every USB camera at once and count bad frames")
    p.add_argument("--seconds", type=float, default=30.0)
    args = p.parse_args()

    cams = [(i, name, uid) for i, (name, uid) in enumerate(list_cameras()) if SKIP not in name]
    if not cams:
        print("No USB cameras found.")
        return 1
    streams = [CameraStream(f"cam{i}", i) for i, _, _ in cams]
    for s in streams:
        s.start()
    print(f"{len(streams)} cameras running together for {args.seconds:.0f} s ...")

    last_seq = [0] * len(streams)
    last_ts = [0.0] * len(streams)
    longest_ms = [0.0] * len(streams)
    start_frames = [s.frames_total for s in streams]
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        for k, s in enumerate(streams):
            pkt = s.latest()
            if pkt.seq != last_seq[k]:
                if last_seq[k]:
                    longest_ms[k] = max(longest_ms[k], (pkt.ts - last_ts[k]) * 1000.0)
                last_seq[k], last_ts[k] = pkt.seq, pkt.ts
        time.sleep(0.002)
    took = time.monotonic() - t0

    VIEWS.mkdir(parents=True, exist_ok=True)
    print(f"{'idx':>3} {'name':<20} {'usb location':<12} {'fps':>5} {'gap ms':>6} {'torn':>4} {'frozen':>6} {'failed':>6}")
    bad = False
    for k, ((i, name, uid), s) in enumerate(zip(cams, streams)):
        fps = (s.frames_total - start_frames[k]) / took
        print(f"{i:>3} {name:<20} {usb_location(uid):<12} {fps:>5.1f} {longest_ms[k]:>6.0f} "
              f"{s.torn_count:>4} {s.frozen_events:>6} {s.read_failures:>6}")
        bad = bad or s.torn_count or s.frozen_events or s.read_failures or fps < 25 or longest_ms[k] > 100
        cv2.imwrite(str(VIEWS / f"check_{i}.png"), s.latest().raw_bgr)
        s.close()
    print(f"Pictures: {VIEWS}/check_<idx>.png")
    print("PROBLEM: see the row with torn, frozen or failed above 0, fps under 25 or a gap over 100 ms"
          if bad else "All clean.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
