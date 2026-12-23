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
from live_imitation.table_objects import EMPTY_TABLE_PICTURE, TableError, TableFinder, picture_lab, reading_as_dict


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


CHECKS_DIR = EMPTY_TABLE_PICTURE.with_name("checks")   # every check and every replaced empty-table picture, kept


def keep_check(stamp: str, frame, entry: dict, marked=None) -> Path:
    """Keep this check: the untouched picture, the marked-up one if there is one, and a line in checks.jsonl."""
    import json

    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    raw = CHECKS_DIR / f"{stamp}_raw.png"
    cv2.imwrite(str(raw), frame)
    if marked is not None:
        cv2.imwrite(str(CHECKS_DIR / f"{stamp}_marked.jpg"), marked)
    with (CHECKS_DIR / "checks.jsonl").open("a") as handle:
        handle.write(json.dumps({"time": stamp, "picture": raw.name, "picture_lab": picture_lab(frame), **entry}) + "\n")
    return raw


def main() -> int:
    p = argparse.ArgumentParser(description="Measure where the objects are on the table (camera only)")
    p.add_argument("--set-empty", action="store_true", help="store this picture as the empty-table reference")
    p.add_argument("--front-cam", type=int, default=None, help="override the overhead camera index")
    p.add_argument("--out", default=None, help="where to save the marked-up picture")
    args = p.parse_args()

    frame = grab_overhead(args.front_cam)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    finder = TableFinder()
    try:
        if args.set_empty:
            _, fit_mm, _ = finder.solve(frame)
            EMPTY_TABLE_PICTURE.parent.mkdir(parents=True, exist_ok=True)
            replaced = None
            if EMPTY_TABLE_PICTURE.exists():   # the picture being replaced is kept, named by when it stopped being used
                CHECKS_DIR.mkdir(parents=True, exist_ok=True)
                replaced = CHECKS_DIR / f"empty_table_until_{stamp}.png"
                EMPTY_TABLE_PICTURE.replace(replaced)
            cv2.imwrite(str(EMPTY_TABLE_PICTURE), frame)
            keep_check(stamp, frame, {"kind": "set_empty", "fit_mm": round(fit_mm, 2), "replaced": replaced.name if replaced else None})
            print(f"Empty-table picture stored: {EMPTY_TABLE_PICTURE}  (tag fit {fit_mm:.2f} mm)")
            if replaced is not None:
                print(f"The one it replaces is kept: {replaced}")
            return 0
        if not EMPTY_TABLE_PICTURE.exists():
            print("No empty-table picture yet. Clear the table and run:  python scripts/table_check.py --set-empty")
            return 1
        finder.set_reference(cv2.imread(str(EMPTY_TABLE_PICTURE)))
        reading = finder.find(frame)
    except TableError as err:
        kept = keep_check(stamp, frame, {"kind": "check", "error": str(err)})
        print(f"Cannot measure: {err}")
        print(f"Picture kept: {kept}")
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
    marked = finder.draw(frame, reading)
    cv2.imwrite(str(out), marked)
    kept = keep_check(stamp, frame, {"kind": "check", **reading_as_dict(reading)}, marked)
    print(f"Marked-up picture: {out}")
    print(f"Kept with every earlier check: {kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
