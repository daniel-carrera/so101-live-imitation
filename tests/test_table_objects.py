"""Offline tests for the table object finder, on a drawn table seen through a made-up tilted camera."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from live_imitation.placement import Layout, Spot, SpotPlan, draw_guide, guide
from live_imitation.table_objects import TableError, TableFinder, colour_name, load_geometry

PX_PER_MM = 2.0
ORIGIN_MM = (-260.0, -220.0)   # table mm at the canvas's top-left corner
CANVAS_MM = (700.0, 600.0)


def _to_canvas(points_mm) -> np.ndarray:
    return ((np.asarray(points_mm, dtype=np.float32) - ORIGIN_MM) * PX_PER_MM).astype(np.float32)


def _flat_table(objects: list[tuple[tuple[float, float], float, tuple[int, int, int]]]) -> np.ndarray:
    """The table seen straight down: light floor, the two tags where the geometry file puts them, flat squares."""
    geometry = load_geometry()
    w, h = int(CANVAS_MM[0] * PX_PER_MM), int(CANVAS_MM[1] * PX_PER_MM)
    canvas = np.full((h, w, 3), 225, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag_id, tag in geometry["tags"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(tag_id), 200)
        src = np.float32([[0, 0], [199, 0], [199, 199], [0, 199]])          # the detector's corner order
        warp = cv2.getPerspectiveTransform(src, _to_canvas(tag["corners"]))
        drawn = cv2.warpPerspective(cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR), warp, (w, h), borderValue=(0, 255, 0))
        covered = cv2.warpPerspective(np.full((200, 200), 255, np.uint8), warp, (w, h)) > 0
        canvas[covered] = drawn[covered]
    for (cx, cy), side, bgr in objects:
        half = side / 2
        corners = _to_canvas([[cx - half, cy - half], [cx + half, cy + half]])
        cv2.rectangle(canvas, tuple(int(v) for v in corners[0]), tuple(int(v) for v in corners[1]), bgr, -1)
    return canvas


def _camera_view(flat: np.ndarray) -> np.ndarray:
    """The same table through a tilted camera, 640 x 480, with the far side at the top and squeezed."""
    h, w = flat.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[110, 30], [530, 30], [630, 470], [10, 470]])
    # table y grows away from the camera, so flip it: far side to the top of the picture
    flipped = cv2.flip(flat, 0)
    return cv2.warpPerspective(flipped, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=(225, 225, 225))


def test_tags_give_a_tight_fit_and_objects_are_found_where_they_were_drawn() -> None:
    finder = TableFinder()
    finder.set_reference(_camera_view(_flat_table([])))
    drawn = [((60.0, 120.0), 30.0, (40, 80, 200)), ((-100.0, 200.0), 40.0, (170, 110, 20)), ((250.0, 60.0), 50.0, (40, 40, 40))]
    reading = finder.find(_camera_view(_flat_table(drawn)))

    assert reading.fit_mm < 1.0, reading.fit_mm
    assert reading.tag_shift_px < 0.5
    assert [o.label for o in reading.objects] == ["blue", "orange", "black"], [o.label for o in reading.objects]
    by_label = {o.label: o for o in reading.objects}
    for (cx, cy), side, _ in drawn:
        obj = min(reading.objects, key=lambda o: np.hypot(o.centre_mm[0] - cx, o.centre_mm[1] - cy))
        # flat squares have no height, so the outline's centre is the true centre ...
        assert np.hypot(obj.centre_mm[0] - cx, obj.centre_mm[1] - cy) < 2.5, (obj.label, obj.centre_mm)
        # ... and the nearest point is on the edge facing the camera (smaller table y)
        assert abs(obj.near_mm[1] - (cy - side / 2)) < 2.5, (obj.label, obj.near_mm)
        assert abs(obj.size_mm[0] - side) < 4.0 and abs(obj.size_mm[1] - side) < 4.0, (obj.label, obj.size_mm)
    assert by_label["black"].colour_rgb[0] < 80


def test_empty_table_reads_as_empty_and_the_arm_zone_is_ignored() -> None:
    finder = TableFinder()
    empty = _camera_view(_flat_table([]))
    finder.set_reference(empty)
    assert finder.find(empty).objects == []
    # something orange where the arm rests (table x 50, y -100) must not be reported
    reading = finder.find(_camera_view(_flat_table([((50.0, -100.0), 60.0, (40, 110, 220))])))
    assert reading.objects == [], [o.label for o in reading.objects]


def test_a_darker_patch_with_the_same_colour_is_not_an_object() -> None:
    finder = TableFinder()
    finder.set_reference(_camera_view(_flat_table([])))
    shadow = _camera_view(_flat_table([((100.0, 150.0), 60.0, (190, 190, 190))]))   # floor 225 -> 190, no colour
    assert finder.find(shadow).objects == []


def test_refuses_when_a_tag_is_hidden_or_the_view_has_moved() -> None:
    finder = TableFinder()
    empty = _camera_view(_flat_table([]))
    finder.set_reference(empty)

    hidden = empty.copy()
    hidden[:, :250] = 225                                    # wipe the left part of the picture: one tag gone
    for picture in (hidden, np.roll(empty, 8, axis=1)):      # and a camera that slid 8 px sideways
        try:
            finder.find(picture)
        except TableError:
            continue
        raise AssertionError("expected TableError")

    try:
        TableFinder().find(empty)
    except TableError:
        pass
    else:
        raise AssertionError("expected TableError without a reference")


def test_colour_names() -> None:
    assert colour_name((198, 83, 54)) == "orange"
    assert colour_name((176, 43, 45)) == "red"
    assert colour_name((25, 117, 169)) == "blue"
    assert colour_name((51, 56, 62)) == "black"


def test_guide_says_how_far_to_move_and_when_the_object_is_on_target() -> None:
    layout = Layout("t", "blue", 30.0, 5.0, (Spot("X", (100.0, 100.0), "practice"), Spot("Y", (60.0, 120.0), "test")))
    finder = TableFinder()
    finder.set_reference(_camera_view(_flat_table([])))
    # a 30 mm blue square centred at (60, 120), and a larger blue thing (a hand) elsewhere: the small one is the object
    frame = _camera_view(_flat_table([((60.0, 120.0), 30.0, (200, 80, 40)), ((250.0, 250.0), 80.0, (200, 80, 40))]))
    reading = finder.find(frame)

    off = guide(layout, layout.spot("X"), reading)
    assert not off.on_target
    assert abs(off.right_mm - 40.0) < 3.0 and abs(off.away_mm + 20.0) < 3.0, (off.right_mm, off.away_mm)
    assert "right" in off.text() and "toward the arm" in off.text(), off.text()

    on = guide(layout, layout.spot("Y"), reading)
    assert on.on_target and on.off_mm < 3.0, on.off_mm

    picture = draw_guide(frame, finder, layout, off)
    assert picture.shape[1] == 1280 and picture.shape[2] == 3

    gone = guide(layout, layout.spot("X"), finder.find(_camera_view(_flat_table([]))))
    assert gone.found is None and not gone.on_target and "not seen" in gone.text()


def test_the_shipped_layout_loads_and_its_spots_are_apart() -> None:
    layout = Layout.load(Path(__file__).resolve().parents[1] / "config" / "layouts" / "cube_6_3.json")
    assert sum(s.role == "practice" for s in layout.spots) == 6 and sum(s.role == "test" for s in layout.spots) == 3
    centres = np.array([s.centre_mm for s in layout.spots])
    gaps = np.linalg.norm(centres[:, None] - centres[None], axis=-1)[np.triu_indices(len(centres), 1)]
    assert gaps.min() >= layout.object_size_mm, gaps.min()


def test_spot_plan_takes_practice_spots_in_turn_and_a_picked_test_spot_once() -> None:
    spots = (Spot("P1", (0, 0), "practice"), Spot("T1", (50, 0), "test"), Spot("P2", (100, 0), "practice"))
    plan = SpotPlan(Layout("t", "blue", 30.0, 5.0, spots))
    assert plan.spot.name == "P1"
    assert plan.episode_done().name == "P2" and plan.episode_done().name == "P1"   # test spot skipped, wraps round
    assert plan.step(+1).name == "T1"                 # picked by hand
    assert plan.episode_done().name == "P1"           # back to the practice spot whose turn it still is
    assert plan.step(-1).name == "P2" and plan.episode_done().name == "P1"


def test_live_spots_follow_the_practice_spots_once_and_then_repeat_among_themselves() -> None:
    spots = (Spot("P1", (0, 0), "practice"), Spot("P2", (100, 0), "practice"), Spot("L1", (20, 0), "live"),
             Spot("L2", (40, 0), "live"), Spot("L3", (60, 0), "live"), Spot("T1", (50, 0), "test"))
    plan = SpotPlan(Layout("t", "blue", 30.0, 5.0, spots))
    order = [plan.spot.name] + [plan.episode_done().name for _ in range(8)]
    assert order == ["P1", "P2", "L1", "L2", "L3", "L1", "L2", "L3", "L1"], order   # the practice spots are not revisited

    layouts = Path(__file__).resolve().parents[1] / "config" / "layouts"
    live, fixed = Layout.load(layouts / "cube_2x2_live.json"), Layout.load(layouts / "cube_2x2.json")
    plan = SpotPlan(live)
    names = [plan.spot.name] + [plan.episode_done().name for _ in range(70)]
    assert names[:10] == [f"D{i:02d}" for i in range(1, 11)] and names[10:70] == [f"L{i:02d}" for i in range(1, 61)] and names[70] == "L01"
    same = lambda role: [(s.name, s.centre_mm) for s in live.spots if s.role == role] == [(s.name, s.centre_mm) for s in fixed.spots if s.role == role]  # noqa: E731
    assert same("practice") and same("test")                                        # the demonstrations and the tests are unchanged
    tests = np.float32([s.centre_mm for s in live.spots if s.role == "test"])
    for s in live.spots:
        if s.role == "live":
            assert np.linalg.norm(tests - np.float32(s.centre_mm), axis=1).min() >= 8.0, s.name   # no live spot sits on a test spot


def test_guide_window_pictures_are_all_one_size() -> None:
    from live_imitation.guide_window import PICTURE_SIZE, render

    layout = Layout("t", "blue", 30.0, 5.0, (Spot("X", (100.0, 100.0), "practice"),))
    finder = TableFinder()
    empty = _camera_view(_flat_table([]))
    finder.set_reference(empty)
    rng = np.random.default_rng(0)
    frames = [np.clip(empty.astype(np.int16) + rng.normal(0, 3, empty.shape), 0, 255).astype(np.uint8) for _ in range(6)]
    frames.append(cv2.flip(empty, 1))                         # tags unreadable: the "cannot measure" picture
    shapes = {render(finder, layout, frame, "X").shape for frame in frames}
    assert shapes == {(PICTURE_SIZE[1], PICTURE_SIZE[0], 3)}, shapes


def test_the_episode_log_keeps_the_untouched_start_picture() -> None:
    import tempfile

    from live_imitation.table_objects import EpisodeTableLog

    empty = _camera_view(_flat_table([]))
    view = _camera_view(_flat_table([((60.0, 80.0), 30.0, (40, 90, 220))]))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cv2.imwrite(str(tmp / "empty.png"), empty)
        log = EpisodeTableLog(tmp, say=lambda _: None, reference_path=tmp / "empty.png")
        log.record(1, view)
        log.record(2, np.zeros_like(view))          # no tags: cannot be measured, the picture is still kept
        log.close()
        log._thread.join(timeout=20)
        assert (cv2.imread(str(tmp / "table" / "ep_0001_start_raw.png")) == view).all()   # lossless, nothing drawn on it
        assert (tmp / "table" / "ep_0001_start.jpg").exists()
        assert (tmp / "table" / "ep_0002_start_raw.png").exists() and not (tmp / "table" / "ep_0002_start.jpg").exists()


def test_a_turned_box_reads_its_turn_and_the_two_edges_check_each_other() -> None:
    from live_imitation.table_objects import reading_as_dict

    finder = TableFinder()
    finder.set_reference(_camera_view(_flat_table([])))
    for turn in (-30.0, -12.0, 0.0, 8.0, 25.0, 40.0):
        flat = _flat_table([])
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        corners = np.array([[-15, -15], [15, -15], [15, 15], [-15, 15]], dtype=np.float32) @ np.array([[c, s], [-s, c]], dtype=np.float32)
        cv2.fillPoly(flat, [_to_canvas(corners + np.float32([60.0, 110.0])).astype(np.int32)], (40, 80, 200))
        reading = finder.find(_camera_view(flat))
        (box,) = reading.objects
        assert abs(box.edge_deg - turn) < 4.0, (turn, box.edge_deg)
        if abs(turn) >= 25:                     # both camera-facing edges are long enough to be seen
            assert box.edge_check_deg is not None and abs(box.edge_check_deg - 90.0) < 8.0, (turn, box.edge_check_deg)
    saved = reading_as_dict(reading)
    assert set(saved["tags_px"]) == {"0", "1"} and len(saved["tags_px"]["0"]) == 4 and "edge_deg" in saved["objects"][0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all table-object tests passed")
