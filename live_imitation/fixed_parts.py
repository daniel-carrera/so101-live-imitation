"""Where the taped-down dark parts sit on the table (an adapter, a coil of cable), and how far they have moved.

Only the rigid part of each is measured. Anything thinner than `THIN_MM` (a cable, an adapter's tail) is
erased from the picture first, because a cable changes shape without the part it belongs to having moved.
Positions are in table millimetres from the two floor tags, so a nudged camera does not read as a moved part.
The table must be light and the parts dark.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from live_imitation.table_objects import ARM_ZONE_MM, EMPTY_TABLE_PICTURE, WORK_AREA_MM, TableFinder

FIXED_PARTS_FILE = EMPTY_TABLE_PICTURE.with_name("fixed_parts.json")

PX_PER_MM = 2.0        # the flattened table picture the measuring is done in
THIN_MM = 8.0          # anything narrower than this is erased: a network cable is about 6 mm, an adapter body 14 mm
MIN_AREA_MM2 = 200.0   # a plug's boot measures 275 to 325 mm2, an adapter body 2,000 to 3,000
TAG_MARGIN_MM = 15.0   # the tags are dark too: they and this much around them are left out
LONG_RATIO = 2.5       # a part this much longer than wide has a direction worth reporting
MATCH_MM = 40.0        # a part further than this from every stored one is new, not a moved one
# How far a part may sit from its stored place before the check says so.
# One picture places a point to about 1.5 mm (kept pictures taken seconds apart, 2026-12-22), so 3 mm is the
# smallest move a single check can report without false alarms.
MOVE_LIMIT_LONG_MM, TURN_LIMIT_DEG, MOVE_LIMIT_ROUND_MM = 3.0, 2.0, 5.0


def refined_finder() -> TableFinder:
    """A table finder whose tag corners are placed to a fraction of a pixel (the stock one rounds to whole pixels)."""
    finder = TableFinder()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    finder._detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    return finder


def measure_parts(frame_bgr: np.ndarray, finder: TableFinder | None = None) -> tuple[list[dict], float]:
    """Every rigid dark part on the table, left to right, and the tags' fit in mm.

    Each part: centre_mm, area_mm2, long_over_wide, angle_deg (None for a round part), outline_px.
    """
    finder = finder or refined_finder()
    px_to_mm, fit_mm, _ = finder.solve(frame_bgr)

    # 1. Flatten the picture onto the table: one pixel is 1 / PX_PER_MM mm everywhere, so sizes mean the same all over.
    x0, x1, y0, y1 = WORK_AREA_MM
    mm_to_flat = np.array([[PX_PER_MM, 0, -x0 * PX_PER_MM], [0, -PX_PER_MM, y1 * PX_PER_MM], [0, 0, 1]])
    size = (int((x1 - x0) * PX_PER_MM), int((y1 - y0) * PX_PER_MM))
    flat = cv2.warpPerspective(frame_bgr, mm_to_flat @ px_to_mm, size, borderValue=(255, 255, 255))
    grey = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)

    # 2. Dark means under half the table's own brightness, so a change of exposure moves the cut-off with it.
    dark = (grey < 0.5 * float(np.median(grey))).astype(np.uint8)
    to_flat = lambda pts_mm: (np.c_[pts_mm, np.ones(len(pts_mm))] @ mm_to_flat.T)[:, :2].astype(np.int32)  # noqa: E731
    for corners in finder._tag_mm.values():
        quad = to_flat(corners)
        cv2.fillConvexPoly(dark, quad, 0)
        cv2.polylines(dark, [quad], True, 0, int(2 * TAG_MARGIN_MM * PX_PER_MM))
    ax0, ax1, _, ay1 = ARM_ZONE_MM
    (fx0, fy1), (fx1, _) = to_flat([[ax0, ay1]])[0], to_flat([[ax1, ay1]])[0]
    dark[fy1:, fx0:fx1] = 0

    # 3. Erase everything thin. What survives is the rigid body of each part.
    k = int(THIN_MM * PX_PER_MM) | 1
    solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)

    flat_to_px = np.linalg.inv(mm_to_flat @ px_to_mm)
    parts = []
    for j in range(1, count):
        area = stats[j, cv2.CC_STAT_AREA] / PX_PER_MM**2
        if area < MIN_AREA_MM2:
            continue
        # 4. Centre and direction from every pixel of the part (not its outline), so one ragged edge barely moves them.
        ys, xs = np.nonzero(labels == j)
        pts = np.c_[xs / PX_PER_MM + x0, y1 - ys / PX_PER_MM]
        centre = pts.mean(axis=0)
        spread, axes = np.linalg.eigh(np.cov((pts - centre).T))
        ratio = float(np.sqrt(spread[1] / max(spread[0], 1e-9)))
        angle = (np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) + 90.0) % 180.0 - 90.0   # the long axis, folded to -90..90
        outline = max(cv2.findContours((labels == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                      key=cv2.contourArea).astype(np.float32).reshape(1, -1, 2)
        parts.append({
            "centre_mm": [round(float(centre[0]), 1), round(float(centre[1]), 1)],
            "area_mm2": round(float(area)),
            "long_over_wide": round(ratio, 1),
            "angle_deg": round(float(angle), 1) if ratio >= LONG_RATIO else None,
            "outline_px": cv2.perspectiveTransform(outline, flat_to_px)[0],
        })
    parts.sort(key=lambda p: p["centre_mm"][0])
    return parts, fit_mm


def compare_parts(stored: dict[str, dict], parts: list[dict]) -> list[dict]:
    """For each stored part: where it is now and how far it moved. `moved` is None when it cannot be found."""
    out = []
    for name, ref in stored.items():
        near = min(parts, key=lambda p: np.hypot(*np.subtract(p["centre_mm"], ref["centre_mm"])), default=None)
        move = None if near is None else float(np.hypot(*np.subtract(near["centre_mm"], ref["centre_mm"])))
        if move is None or move > MATCH_MM:
            out.append({"name": name, "found": False, "moved": None})
            continue
        turn = None
        if ref.get("angle_deg") is not None and near["angle_deg"] is not None:
            turn = (near["angle_deg"] - ref["angle_deg"] + 90.0) % 180.0 - 90.0
        limit = MOVE_LIMIT_LONG_MM if ref.get("angle_deg") is not None else MOVE_LIMIT_ROUND_MM
        out.append({
            "name": name, "found": True, "centre_mm": near["centre_mm"], "angle_deg": near["angle_deg"],
            "move_mm": round(move, 1), "turn_deg": None if turn is None else round(turn, 1), "limit_mm": limit,
            "moved": move > limit or (turn is not None and abs(turn) > TURN_LIMIT_DEG),
            "outline_px": near["outline_px"],
        })
    return out


def store_parts(names: list[str], parts: list[dict], stamp: str, path: Path = FIXED_PARTS_FILE) -> dict[str, dict]:
    """Name the parts left to right and store them as the places to compare against from now on."""
    if len(names) != len(parts):
        raise ValueError(f"{len(names)} names given, {len(parts)} parts on the table")
    stored = {n: {k: v for k, v in p.items() if k != "outline_px"} for n, p in zip(names, parts)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"set": stamp, "parts": stored}, indent=2) + "\n")
    return stored


def load_parts(path: Path = FIXED_PARTS_FILE) -> dict[str, dict] | None:
    return json.loads(path.read_text())["parts"] if path.exists() else None


def draw_parts(frame_bgr: np.ndarray, items: list[dict], labels: list[str]) -> np.ndarray:
    picture = frame_bgr.copy()
    for item, label in zip(items, labels):
        outline = item["outline_px"].astype(np.int32)
        colour = (0, 0, 255) if item.get("moved") else (0, 200, 0)
        cv2.polylines(picture, [outline], True, colour, 2)
        x, y = outline.min(axis=0)
        cv2.putText(picture, label, (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return picture
