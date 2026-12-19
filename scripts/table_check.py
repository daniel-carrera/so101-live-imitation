#!/usr/bin/env python3
"""Where are the objects on the table right now? Overhead camera only: the arm is not touched.

  python scripts/table_check.py --set-empty   # table cleared (tags and parked arm only): store the reference picture
  python scripts/table_check.py               # list every object with its position in table millimetres

The picture is taken the same way the live session takes it (640 x 480, same exposure settings), so the
stored empty-table picture is also the one `run_live.py` compares against. Do not run this while a live
session has the camera.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from live_imitation.cameras import CameraStream, discover_macos_cameras
from live_imitation.table_objects import EMPTY_TABLE_PICTURE, TableError, TableFinder


def grab_overhead(front_index: int | None, settle_s: float = 2.0):
    names, auto_front, _ = discover_macos_cameras()
    index = front_index if front_index is not None else auto_front
    if index is None:
        raise RuntimeError(f"overhead camera not found (detected: {names})")
    stream = CameraStream("front", index)
    stream.start()
    time.sleep(settle_s)   # exposure and focus settle
    frame = stream.latest().raw_bgr.copy()
    stream.close()
    return frame


def main() -> int:
    p = argparse.ArgumentParser(description="Measure where the objects are on the table (camera only)")
    p.add_argument("--set-empty", action="store_true", help="store this picture as the empty-table reference")
    p.add_argument("--front-cam", type=int, default=None, help="override the overhead camera index")
    p.add_argument("--out", default=None, help="where to save the marked-up picture")
    args = p.parse_args()

    frame = grab_overhead(args.front_cam)
    finder = TableFinder()
    try:
        if args.set_empty:
            _, fit_mm, _ = finder.solve(frame)
            EMPTY_TABLE_PICTURE.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(EMPTY_TABLE_PICTURE), frame)
            print(f"Empty-table picture stored: {EMPTY_TABLE_PICTURE}  (tag fit {fit_mm:.2f} mm)")
            return 0
        if not EMPTY_TABLE_PICTURE.exists():
            print("No empty-table picture yet. Clear the table and run:  python scripts/table_check.py --set-empty")
            return 1
        finder.set_reference(cv2.imread(str(EMPTY_TABLE_PICTURE)))
        reading = finder.find(frame)
    except TableError as err:
        print(f"Cannot measure: {err}")
        return 1

    print(f"Tag fit {reading.fit_mm:.2f} mm, tags {reading.tag_shift_px:.1f} px from the empty-table picture")
    if not reading.objects:
        print("No objects on the table.")
    for obj in reading.objects:
        print(
            f"  {obj.label:10s} nearest point ({obj.near_mm[0]:6.1f}, {obj.near_mm[1]:6.1f}) mm"
            f"   outline centre ({obj.centre_mm[0]:6.1f}, {obj.centre_mm[1]:6.1f}) mm"
            f"   outline {obj.size_mm[0]:.0f} x {obj.size_mm[1]:.0f} mm"
        )
    out = Path(args.out) if args.out else EMPTY_TABLE_PICTURE.with_name("last_check.png")
    cv2.imwrite(str(out), finder.draw(frame, reading))
    print(f"Marked-up picture: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
