#!/usr/bin/env python3
"""Save one full-size picture from each camera, under a name. Cameras only: the arm is not touched.

    python scripts/snap_views.py cube_C2
    python scripts/snap_views.py hexagon_C2

Pictures go to results/table/views/<name>_front.png and <name>_wrist.png at the cameras' own size
(640x480), so the same scene can later be shrunk to 140 or 280 pixels and compared.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from live_imitation.cameras import CameraStream, discover_macos_cameras

VIEWS = Path(__file__).resolve().parents[1] / "results" / "table" / "views"


def main() -> int:
    p = argparse.ArgumentParser(description="Save one full-size picture from each camera (camera only)")
    p.add_argument("name", help="what is in the picture, e.g. cube_C2")
    p.add_argument("--settle", type=float, default=2.0, help="seconds to let exposure and focus settle")
    args = p.parse_args()

    names, front, wrist = discover_macos_cameras()
    if front is None or wrist is None:
        print(f"Could not find both cameras (detected: {names})")
        return 1
    streams = {"front": CameraStream("front", front), "wrist": CameraStream("wrist", wrist)}
    for s in streams.values():
        s.start()
    time.sleep(args.settle)
    VIEWS.mkdir(parents=True, exist_ok=True)
    for view, s in streams.items():
        frame = s.latest().raw_bgr.copy()
        out = VIEWS / f"{args.name}_{view}.png"
        cv2.imwrite(str(out), frame)
        print(f"saved {out}  {frame.shape[1]}x{frame.shape[0]}")
        s.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
