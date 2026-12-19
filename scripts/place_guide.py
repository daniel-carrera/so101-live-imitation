#!/usr/bin/env python3
"""Live placement guide: shows where the object should go and how far it is from there. Camera only.

  python scripts/place_guide.py                       # walk through the layout's spots
  python scripts/place_guide.py --spot B1             # start at one spot

Keys (click the window first):  n = next spot   p = previous spot   q = quit
Needs the empty-table picture (python scripts/table_check.py --set-empty). Do not run while a live session
has the camera. The arm is never touched.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from live_imitation.cameras import CameraStream, discover_macos_cameras
from live_imitation.guide_window import PICTURE_SIZE
from live_imitation.placement import Layout, draw_guide, guide
from live_imitation.table_objects import EMPTY_TABLE_PICTURE, TableError, TableFinder

DEFAULT_LAYOUT = Path(__file__).resolve().parents[1] / "config" / "layouts" / "cube_6_3.json"
STEADY_FRAMES = 8   # on target for this many pictures in a row counts as placed


def main() -> int:
    p = argparse.ArgumentParser(description="Live guide for placing the object on a planned spot (camera only)")
    p.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    p.add_argument("--spot", default=None, help="spot to start at, for example B1")
    p.add_argument("--front-cam", type=int, default=None)
    args = p.parse_args()

    layout = Layout.load(args.layout)
    if not EMPTY_TABLE_PICTURE.exists():
        print("No empty-table picture yet. Clear the table and run:  python scripts/table_check.py --set-empty")
        return 1
    finder = TableFinder()
    finder.set_reference(cv2.imread(str(EMPTY_TABLE_PICTURE)))

    names, auto_front, _ = discover_macos_cameras()
    index = args.front_cam if args.front_cam is not None else auto_front
    if index is None:
        print(f"Overhead camera not found (detected: {names})")
        return 1
    stream = CameraStream("front", index)
    stream.start()

    order = [s.name for s in layout.spots]
    at = order.index(args.spot) if args.spot else 0
    window = "Placement guide   n = next   p = previous   q = quit"
    steady, last_seq, picture = 0, -1, None
    print(f"Layout {layout.name}: {', '.join(order)}. Click the window, then n / p / q.")
    try:
        while True:
            packet = stream.latest()
            if packet is not None and packet.seq != last_seq:
                last_seq = packet.seq
                spot = layout.spot(order[at])
                try:
                    guidance = guide(layout, spot, finder.find(packet.raw_bgr))
                    steady = steady + 1 if guidance.on_target else 0
                    drawn = draw_guide(packet.raw_bgr, finder, layout, guidance)
                    picture = np.full((PICTURE_SIZE[1], PICTURE_SIZE[0], 3), 40, dtype=np.uint8)   # fixed size: no resizing window
                    h = min(drawn.shape[0], PICTURE_SIZE[1])
                    picture[:h] = drawn[:h]
                    if steady >= STEADY_FRAMES:
                        cv2.putText(picture, "PLACED", (picture.shape[1] - 190, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 200, 80), 3, cv2.LINE_AA)
                except TableError as err:   # a hand over a tag, usually: keep the last picture and say why
                    steady = 0
                    if picture is not None:
                        cv2.rectangle(picture, (0, 0), (picture.shape[1], 52), (40, 40, 40), -1)
                        cv2.putText(picture, f"cannot measure: {str(err)[:70]}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2, cv2.LINE_AA)
                if picture is not None:
                    cv2.imshow(window, picture)
            key = cv2.waitKey(15) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("n"), ord("p")):
                at = (at + (1 if key == ord("n") else -1)) % len(order)
                steady = 0
            time.sleep(0.005)
    finally:
        stream.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
