#!/usr/bin/env python3
"""Where are the objects on the table right now? Overhead camera only: the arm is not touched.

  python scripts/table_check.py --set-empty   # table cleared (tags and parked arm only): store the reference picture
  python scripts/table_check.py               # list every object with its position in table millimetres
  python scripts/table_check.py --set-fixed adapter coil plug   # name the taped-down dark parts, left to right, and store where they are

Once fixed parts are stored, every check also says how far each has moved from its stored place.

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
from live_imitation.fixed_parts import FIXED_PARTS_FILE, compare_parts, draw_parts, load_parts, measure_parts, store_parts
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


def without_outline(item: dict) -> dict:
    return {k: v for k, v in item.items() if k != "outline_px"}


def set_fixed(names: list[str], frame, stamp: str) -> int:
    parts, fit_mm = measure_parts(frame)
    for part in parts:
        angle = "" if part["angle_deg"] is None else f"   long axis {part['angle_deg']:.1f} deg"
        print(f"  centre ({part['centre_mm'][0]:6.1f}, {part['centre_mm'][1]:6.1f}) mm   {part['area_mm2']} mm2{angle}")
    marked = draw_parts(frame, parts, names if len(names) == len(parts) else [str(i + 1) for i in range(len(parts))])
    cv2.imwrite(str(FIXED_PARTS_FILE.with_name("last_fixed.png")), marked)
    if len(names) != len(parts):
        print(f"{len(parts)} rigid dark parts found (listed left to right) but {len(names)} names given: nothing stored.")
        print(f"Numbered picture: {FIXED_PARTS_FILE.with_name('last_fixed.png')}")
        return 1
    stored = store_parts(names, parts, stamp)
    keep_check(stamp, frame, {"kind": "set_fixed", "fit_mm": round(fit_mm, 2), "fixed_parts": stored}, marked)
    print(f"Stored left to right as {', '.join(names)}: {FIXED_PARTS_FILE}")
    return 0


def check_fixed(frame) -> tuple[list[dict], object] | None:
    """Print how far each stored fixed part has moved. None when no fixed parts are stored."""
    stored = load_parts()
    if stored is None:
        return None
    parts, _ = measure_parts(frame)
    items = compare_parts(stored, parts)
    print("Fixed parts against their stored places:")
    for item in items:
        if not item["found"]:
            print(f"  {item['name']:10s} NOT FOUND near its stored place")
            continue
        turn = "" if item["turn_deg"] is None else f", turned {item['turn_deg']:+.1f} deg"
        flag = f"   MOVED (limit {item['limit_mm']:.0f} mm, 2 deg)" if item["moved"] else ""
        print(f"  {item['name']:10s} ({item['centre_mm'][0]:6.1f}, {item['centre_mm'][1]:6.1f}) mm   moved {item['move_mm']:.1f} mm{turn}{flag}")
    found = [i for i in items if i["found"]]
    marked = draw_parts(frame, found, [f"{i['name']} {i['move_mm']:.1f} mm" for i in found])
    cv2.imwrite(str(FIXED_PARTS_FILE.with_name("last_fixed.png")), marked)
    return [without_outline(i) for i in items], marked


def main() -> int:
    p = argparse.ArgumentParser(description="Measure where the objects are on the table (camera only)")
    p.add_argument("--set-empty", action="store_true", help="store this picture as the empty-table reference")
    p.add_argument("--set-fixed", nargs="+", metavar="NAME", help="names for the taped-down dark parts, left to right: store where they are now")
    p.add_argument("--front-cam", type=int, default=None, help="override the overhead camera index")
    p.add_argument("--out", default=None, help="where to save the marked-up picture")
    args = p.parse_args()

    frame = grab_overhead(args.front_cam)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    finder = TableFinder()
    fixed = None
    try:
        if args.set_fixed:
            return set_fixed(args.set_fixed, frame, stamp)
        if not args.set_empty:
            checked = check_fixed(frame)
            fixed = checked[0] if checked else None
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
        kept = keep_check(stamp, frame, {"kind": "check", "error": str(err), "fixed_parts": fixed})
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
    kept = keep_check(stamp, frame, {"kind": "check", **reading_as_dict(reading), "fixed_parts": fixed}, marked)
    print(f"Marked-up picture: {out}")
    print(f"Kept with every earlier check: {kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
