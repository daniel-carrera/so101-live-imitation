#!/usr/bin/env python3
"""Fixed parts: a drawn table with an adapter (with a thin tail), a ring of cable and a free cable.

Checks that only the rigid bodies are measured, that a moved cable changes nothing, and that a moved
or turned adapter is reported. Run:  python tests/test_fixed_parts.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from live_imitation.fixed_parts import compare_parts, measure_parts
from live_imitation.table_objects import TableFinder


def table_picture(adapter_mm=(-90.0, 30.0), adapter_deg=0.0, cable_end_mm=(40.0, 10.0)):
    """A 640 x 480 view straight down: 1 px = 1.25 mm, table x to the right, table y up."""
    finder = TableFinder()
    to_px = lambda p: (int(round(300 + p[0] / 1.25)), int(round(330 - p[1] / 1.25)))  # noqa: E731
    img = np.full((480, 640, 3), 210, np.uint8)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag_id, corners in finder._tag_mm.items():
        dst = np.float32([(300 + c[0] / 1.25, 330 - c[1] / 1.25) for c in corners])   # not rounded: half a pixel here is millimetres further out
        tag = cv2.cvtColor(cv2.aruco.generateImageMarker(aruco, tag_id, 200), cv2.COLOR_GRAY2BGR)
        tag = cv2.copyMakeBorder(tag, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        src = np.float32([[40, 40], [240, 40], [240, 240], [40, 240]])
        full = np.float32([[0, 0], [280, 0], [280, 280], [0, 280]])
        m = cv2.getPerspectiveTransform(src, dst)
        quad = cv2.perspectiveTransform(full[None], m)[0].astype(np.int32)
        warped = cv2.warpPerspective(tag, m, (640, 480), borderValue=(210, 210, 210))
        mask = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(mask, quad, 1)
        img[mask > 0] = warped[mask > 0]
    # Adapter body 110 x 14 mm, with a 5 mm tail leaving its left end.
    c, s = np.cos(np.radians(adapter_deg)), np.sin(np.radians(adapter_deg))
    box = [(adapter_mm[0] + c * u - s * v, adapter_mm[1] + s * u + c * v) for u, v in ((-55, -7), (55, -7), (55, 7), (-55, 7))]
    cv2.fillConvexPoly(img, np.int32([to_px(p) for p in box]), (40, 40, 40))
    left = (adapter_mm[0] - 55 * c, adapter_mm[1] - 55 * s)
    cv2.line(img, to_px(left), to_px((left[0] - 60, left[1] - 40)), (30, 30, 30), 4)
    # Coil: a ring 30 mm thick. Free cable from the ring to wherever the plug lies.
    cv2.circle(img, to_px((85.0, 165.0)), 44, (30, 30, 30), 24)
    cv2.line(img, to_px((140.0, 165.0)), to_px(cable_end_mm), (30, 30, 30), 4)
    return img


class DrawnTable(TableFinder):
    """The drawn picture's exact conversion, so the test checks the measuring and not the tag detector."""

    def solve(self, frame_bgr):
        return np.array([[1.25, 0, -375.0], [0, -1.25, 412.5], [0, 0, 1]]), 0.0, {}


def measure(picture):
    return measure_parts(picture, DrawnTable())


def main() -> int:
    from live_imitation.fixed_parts import refined_finder

    _, fit, _ = refined_finder().solve(table_picture())
    assert fit < 1.5, f"the two tags should be found in the drawn picture (fit {fit:.2f} mm)"
    parts, _ = measure(table_picture())
    assert len(parts) == 2, f"expected the adapter and the coil only, got {len(parts)}"
    adapter, coil = parts
    assert np.hypot(adapter["centre_mm"][0] + 90, adapter["centre_mm"][1] - 30) < 1.5, adapter
    assert adapter["angle_deg"] is not None and abs(adapter["angle_deg"]) < 1.0, adapter
    assert np.hypot(coil["centre_mm"][0] - 85, coil["centre_mm"][1] - 165) < 2.0 and coil["angle_deg"] is None, coil
    stored = {"adapter": adapter, "coil": coil}

    same = compare_parts(stored, measure(table_picture(cable_end_mm=(10.0, 60.0)))[0])
    assert all(i["found"] and not i["moved"] and i["move_mm"] < 1.0 for i in same), same

    shifted = {i["name"]: i for i in compare_parts(stored, measure(table_picture(adapter_mm=(-86.0, 30.0)))[0])}
    assert shifted["adapter"]["moved"] and 3.0 < shifted["adapter"]["move_mm"] < 5.0, shifted["adapter"]
    assert not shifted["coil"]["moved"]

    turned = {i["name"]: i for i in compare_parts(stored, measure(table_picture(adapter_deg=4.0))[0])}
    assert turned["adapter"]["moved"] and 3.0 < turned["adapter"]["turn_deg"] < 5.0, turned["adapter"]

    gone = compare_parts({"hub": {"centre_mm": [300.0, -100.0], "angle_deg": None}}, parts)
    assert gone[0]["found"] is False
    print(f"fixed parts: all checks passed (tag fit {fit:.2f} mm)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
