#!/usr/bin/env python3
"""Zero-motor preview of the exact 140x140 side-by-side network crops (FRONT | WRIST).

Use this to position your cylinder/socket fixture, verify lighting & orientation, and
confirm nothing sits outside the centered 140x140 crops before starting a live session.
Press Ctrl-C in Terminal to close.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.cameras import WRIST_NAME, CameraStream, DualCameraRig, discover_macos_cameras
from live_imitation.viewer import MODE_STANDBY, NetViewDisplay


def main() -> None:
    p = argparse.ArgumentParser(description="Preview exact 140x140 network camera crops (no motors)")
    p.add_argument("--front-cam", type=int, default=None, help="Override front camera index")
    p.add_argument("--wrist-cam", type=int, default=None, help="Override wrist camera index")
    p.add_argument("--third-cam", type=int, nargs="?", const=-1, default=None,
                   help="Also show a third camera (no index: the other WowRobo camera)")
    p.add_argument("--tile-px", type=int, default=420, help="Upscaled square tile size in px (default 420)")
    args = p.parse_args()

    names, f_idx, w_idx = discover_macos_cameras()
    if args.front_cam is not None:
        f_idx = args.front_cam
    if args.wrist_cam is not None:
        w_idx = args.wrist_cam
    if f_idx is None or w_idx is None:
        raise RuntimeError(f"Could not find both USB cameras (detected: {names})")

    print(f"Previewing front=[{f_idx}] {names[f_idx]}, wrist=[{w_idx}] {names[w_idx]} (Ctrl-C to quit)")
    cams = DualCameraRig(f_idx, w_idx, size=140)
    third = None
    if args.third_cam is not None:
        t_idx = args.third_cam
        if t_idx < 0:
            others = [i for i, n in enumerate(names) if n == WRIST_NAME and i != w_idx]
            if not others:
                raise SystemExit(f"--third-cam: no second {WRIST_NAME} camera found (found: {names})")
            t_idx = others[0]
        print(f"Third camera: [{t_idx}] {names[t_idx]}")
        third = CameraStream("third", t_idx, size=140)
        third.start()
    viewer = NetViewDisplay(tile_px=args.tile_px, title="SO-101 Camera Preview — Exact 140x140 Network View",
                            tiles=3 if third is not None else 2)
    cams.start()
    viewer.start()
    try:
        while True:
            pair, meta = cams.get_pair()
            banner = f"PREVIEW (no motors) | age={meta['max_age_ms']:.1f}ms skew={meta['skew_ms']:.1f}ms | Ctrl-C to quit"
            viewer.publish(pair, MODE_STANDBY, banner, third=third.latest().rgb if third is not None else None)
            time.sleep(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        if third is not None:
            third.close()
        cams.close()
        print("Preview closed.")


if __name__ == "__main__":
    main()
