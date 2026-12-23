"""Where the objects are on the table, in millimetres, from the overhead camera.

How it works
------------
1. The two floor AprilTags have known corner positions in a table frame (config/table_geometry.json).
   Finding their eight corners in a picture gives the conversion from pixels to table millimetres.
2. A picture of the empty table (tags and parked arm only) is the reference. Anything that differs
   from it in a later picture is an object, whatever its colour or shape.
3. Each object is reported twice: the centre of its outline, and its point nearest the camera.
   The camera looks down at an angle, so it sees an object's top and front and the outline's centre
   leans away from the camera. The nearest point touches the table, so it is the exact one.

Nothing here moves the arm or talks to it. It only reads pictures.
"""
from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

GEOMETRY_PATH = Path(__file__).resolve().parents[1] / "config" / "table_geometry.json"
# The empty-table picture (tags and parked arm only), taken with `scripts/table_check.py --set-empty`.
EMPTY_TABLE_PICTURE = Path(__file__).resolve().parents[1] / "results" / "table" / "empty_table.png"

# Changes inside this rectangle of the table (x0, x1, y0, y1 in mm) are ignored: it is where the arm rests,
# and the arm never looks exactly as it did in the empty picture (gripper open or closed, a cable moved).
ARM_ZONE_MM = (-40.0, 150.0, -400.0, -20.0)
# Changes outside this rectangle are ignored too: the light box's walls and whatever moves behind them.
WORK_AREA_MM = (-230.0, 390.0, -190.0, 330.0)

COLOUR_CHANGE = 12.0      # a pixel counts as changed if its colour moved this far (Lab a/b units) ...
BRIGHTNESS_CHANGE = 60.0  # ... or its brightness moved this far. A shadow darkens by less and keeps its colour.
MIN_AREA_MM2 = 150.0      # smaller patches are noise (a 30 mm cube shows about 2,000 mm2)
MAX_TAG_SHIFT_PX = 3.0    # at 640 px wide: beyond this the camera or a tag moved since the empty picture


class TableError(RuntimeError):
    """The picture cannot be tied to the table, or the empty-table reference no longer matches it."""


@dataclass(frozen=True)
class TableObject:
    label: str                         # colour name, numbered when two share a colour: "orange", "orange-2"
    colour_rgb: tuple[int, int, int]   # average colour of the object's pixels
    centre_mm: tuple[float, float]     # centre of the outline (leans away from the camera)
    near_mm: tuple[float, float]       # point nearest the camera (on the table: exact)
    size_mm: tuple[float, float]       # outline's extent along table x and y
    outline_px: np.ndarray = field(repr=False, compare=False)  # (N, 2) picture coordinates, for drawing
    edge_deg: float | None = None        # direction of its camera-facing bottom edges in the table frame, folded to -45..45
    edge_check_deg: float | None = None  # angle between those two edges when both are seen: about 90 for a box


@dataclass(frozen=True)
class TableReading:
    objects: list[TableObject]
    fit_mm: float        # how well the eight tag corners fit one flat table (0.2 to 0.8 is normal)
    tag_shift_px: float  # how far the tags sit from where they were in the empty picture
    tags_px: dict[int, np.ndarray] | None = None  # each tag's four corners in the picture (at 640 px wide): a record of camera drift


def load_geometry(path: Path | str = GEOMETRY_PATH) -> dict:
    return json.loads(Path(path).read_text())


def colour_name(rgb: tuple[int, int, int]) -> str:
    h, s, v = colorsys.rgb_to_hsv(*(c / 255.0 for c in rgb))
    if v < 0.30:
        return "black"
    if s < 0.20:
        return "white" if v > 0.75 else "grey"
    deg = h * 360.0
    for limit, name in ((8, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (260, "blue"), (345, "purple")):
        if deg < limit:
            return name
    return "red"


def bottom_edge_deg(patch: np.ndarray, px_to_mm: np.ndarray) -> tuple[float | None, float | None]:
    """How a box-shaped object is turned on the table, from its outline in the picture.

    The lowest pixel of the object in each picture column lies on the table, on the one or two bottom edges that
    face the camera. Those points, in table mm, are fitted with two straight lines. The result is the lines'
    direction folded to -45..45 degrees (a box looks the same every quarter turn), and the angle between the two
    lines when both are seen, which should be about 90: that is the check that the reading can be trusted.
    """
    columns = np.flatnonzero(patch.any(axis=0))
    if len(columns) < 8:
        return None, None
    low = np.float32([[x, np.flatnonzero(patch[:, x]).max() + 0.5] for x in columns])
    mm = cv2.perspectiveTransform(low[None], px_to_mm)[0].astype(np.float64)

    def best_line(points: np.ndarray) -> np.ndarray:   # the straight line most points lie on (within 1 mm)
        best = np.zeros(len(points), dtype=bool)
        step = max(1, len(points) // 24)
        for i in range(0, len(points), step):
            for j in range(i + step, len(points), step):
                along = points[j] - points[i]
                length = np.linalg.norm(along)
                if length < 5.0:
                    continue
                on_it = np.abs((points - points[i]) @ (np.array([-along[1], along[0]]) / length)) < 1.0
                if on_it.sum() > best.sum():
                    best = on_it
        return best

    def direction(points: np.ndarray) -> tuple[float, float]:   # degrees, and the length covered in mm
        along = np.linalg.svd(points - points.mean(axis=0))[2][0]
        return float(np.degrees(np.arctan2(along[1], along[0]))), float(np.ptp(points @ along))

    first = best_line(mm)
    if first.sum() < 5:
        return None, None
    angle1, length1 = direction(mm[first])
    turn = length1 * np.exp(1j * np.radians(4 * angle1))   # times 4: directions a quarter turn apart add up
    check = None
    rest = mm[~first]
    if len(rest) >= 5:
        second = best_line(rest)
        if second.sum() >= 5:
            angle2, length2 = direction(rest[second])
            if length2 > 6.0:
                check = float(abs((angle1 - angle2 + 90.0) % 180.0 - 90.0))
                if check > 70.0:
                    turn += length2 * np.exp(1j * np.radians(4 * angle2))
    return float(np.degrees(np.angle(turn)) / 4.0), check


class TableFinder:
    def __init__(self, geometry: dict | None = None) -> None:
        self.geometry = geometry or load_geometry()
        self._tag_mm = {int(k): np.asarray(v["corners"], dtype=np.float32) for k, v in self.geometry["tags"].items()}
        self._detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
        self._ref_lab: np.ndarray | None = None
        self._ref_tags_px: dict[int, np.ndarray] | None = None

    # ------------------------------------------------------------------ pixels -> table millimetres

    def solve(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, dict[int, np.ndarray]]:
        """The 3 x 3 conversion from picture pixels to table mm, its fit in mm, and the tags' corners in pixels."""
        corners, ids, _ = self._detector.detectMarkers(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        seen = {int(i): c[0] for i, c in zip(ids.ravel(), corners)} if ids is not None else {}
        missing = sorted(set(self._tag_mm) - set(seen))
        if missing:
            raise TableError(f"tag {missing} not visible: both floor tags must be in the overhead picture")
        px = np.concatenate([seen[i] for i in sorted(self._tag_mm)])
        mm = np.concatenate([self._tag_mm[i] for i in sorted(self._tag_mm)])
        px_to_mm, _ = cv2.findHomography(px, mm, 0)
        gap = cv2.perspectiveTransform(px[None], px_to_mm)[0] - mm
        return px_to_mm, float(np.sqrt((gap**2).sum(axis=1).mean())), seen

    # ------------------------------------------------------------------ the empty-table reference

    def set_reference(self, empty_bgr: np.ndarray) -> None:
        _, _, tags_px = self.solve(empty_bgr)
        self._ref_lab = self._lab(empty_bgr)
        self._ref_tags_px = tags_px

    @property
    def has_reference(self) -> bool:
        return self._ref_lab is not None

    @staticmethod
    def _lab(frame_bgr: np.ndarray) -> np.ndarray:
        scale = frame_bgr.shape[1] / 640.0
        return cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (0, 0), 1.5 * scale), cv2.COLOR_BGR2LAB).astype(np.int16)

    # ------------------------------------------------------------------ the objects

    def find(self, frame_bgr: np.ndarray) -> TableReading:
        if self._ref_lab is None or self._ref_tags_px is None:
            raise TableError("no empty-table picture yet: call set_reference first")
        if frame_bgr.shape != self._ref_lab.shape:
            raise TableError(f"picture is {frame_bgr.shape}, the empty-table picture was {self._ref_lab.shape}")
        scale = frame_bgr.shape[1] / 640.0
        px_to_mm, fit_mm, tags_px = self.solve(frame_bgr)
        shift = max(float(np.abs(tags_px[i] - self._ref_tags_px[i]).max()) for i in tags_px) / scale
        if shift > MAX_TAG_SHIFT_PX:
            raise TableError(
                f"the tags sit {shift:.1f} px from where they were in the empty-table picture: "
                "the camera or a tag has moved, so take the empty-table picture again"
            )

        # 1. What changed against the empty table: a different colour, or a large jump in brightness.
        lab = self._lab(frame_bgr)
        colour = np.hypot(lab[..., 1] - self._ref_lab[..., 1], lab[..., 2] - self._ref_lab[..., 2])
        bright = np.abs(lab[..., 0] - self._ref_lab[..., 0])
        changed = (colour > COLOUR_CHANGE) | (bright > BRIGHTNESS_CHANGE)

        # 2. Keep only the part of the table where objects can be: inside the work area, outside the arm's zone.
        h, w = changed.shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        table = cv2.perspectiveTransform(np.stack([xs, ys], axis=-1).reshape(1, -1, 2), px_to_mm).reshape(h, w, 2)
        tx, ty = table[..., 0], table[..., 1]
        inside = lambda box: (tx > box[0]) & (tx < box[1]) & (ty > box[2]) & (ty < box[3])  # noqa: E731
        changed &= inside(WORK_AREA_MM) & ~inside(ARM_ZONE_MM)

        # 3. Tidy the mask (drop specks, close small holes) and split it into separate patches.
        k = int(5 * scale) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)

        found = []
        for j in range(1, count):
            patch = (labels == j).astype(np.uint8)
            outline = max(cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
            hull_mm = cv2.perspectiveTransform(cv2.convexHull(outline).astype(np.float32).reshape(1, -1, 2), px_to_mm)[0]
            if cv2.contourArea(hull_mm) < MIN_AREA_MM2:
                continue
            # 4. Two positions. The camera is at the bottom of the picture, so the lowest pixels are the nearest.
            pys, pxs = np.nonzero(patch)
            lowest = pys >= pys.max() - 2 * scale
            near_px = (float(pxs[lowest].mean()), float(pys.max()))
            to_mm = lambda p: tuple(float(v) for v in cv2.perspectiveTransform(np.float32([[p]]), px_to_mm)[0, 0])  # noqa: E731
            rgb = tuple(int(c) for c in frame_bgr[patch > 0].mean(axis=0)[::-1])
            span = hull_mm.max(axis=0) - hull_mm.min(axis=0)
            found.append((to_mm(tuple(centroids[j])), to_mm(near_px), (float(span[0]), float(span[1])), rgb, outline[:, 0, :],
                          bottom_edge_deg(patch, px_to_mm)))

        # 5. Name each by colour, left to right, numbering repeats.
        found.sort(key=lambda item: item[0][0])
        objects, used = [], {}
        for centre, near, size, rgb, outline, (edge_deg, edge_check_deg) in found:
            name = colour_name(rgb)
            used[name] = used.get(name, 0) + 1
            label = name if used[name] == 1 else f"{name}-{used[name]}"
            objects.append(TableObject(label, rgb, centre, near, size, outline, edge_deg, edge_check_deg))
        return TableReading(objects, fit_mm, shift, {i: tags_px[i] / scale for i in sorted(tags_px)})

    # ------------------------------------------------------------------ a picture for a person

    def draw(self, frame_bgr: np.ndarray, reading: TableReading) -> np.ndarray:
        """A copy of the picture with the grid, the ignored arm zone and each object's outline and position."""
        picture = frame_bgr.copy()
        scale = picture.shape[1] / 640.0
        px_to_mm, _, _ = self.solve(frame_bgr)
        mm_to_px = np.linalg.inv(px_to_mm)
        to_px = lambda pts: cv2.perspectiveTransform(np.float32([pts]), mm_to_px)[0].astype(np.int32)  # noqa: E731
        thin, thick = max(1, int(scale)), max(1, int(2 * scale))

        grid = self.geometry["grid"]
        width, height, cell = grid["cols"] * grid["cell_mm"], grid["rows"] * grid["cell_mm"], grid["cell_mm"]
        for x in np.arange(0, width + 1, cell):
            cv2.polylines(picture, [to_px([[x, 0], [x, height]])], False, (200, 160, 0), thin)
        for y in np.arange(0, height + 1, cell):
            cv2.polylines(picture, [to_px([[0, y], [width, y]])], False, (200, 160, 0), thin)
        x0, x1, _, y1 = ARM_ZONE_MM
        cv2.polylines(picture, [to_px([[x0, y1 - 150], [x0, y1], [x1, y1], [x1, y1 - 150]])], False, (160, 160, 160), thin)

        for obj in reading.objects:
            cv2.polylines(picture, [obj.outline_px.astype(np.int32)], True, (0, 255, 0), thick)
            near = tuple(int(v) for v in to_px([obj.near_mm])[0])
            cv2.circle(picture, near, int(3 * scale), (255, 0, 255), -1)
            top_left = obj.outline_px.min(axis=0)
            text = f"{obj.label} ({obj.near_mm[0]:.0f}, {obj.near_mm[1]:.0f})"
            cv2.putText(picture, text, (int(top_left[0]), int(top_left[1] - 5 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 0, 255), thick, cv2.LINE_AA)
        return picture


def reading_as_dict(reading: TableReading) -> dict:
    """Plain numbers for a log file."""
    return {
        "fit_mm": round(reading.fit_mm, 2),
        "tag_shift_px": round(reading.tag_shift_px, 2),
        "objects": [
            {
                "label": o.label,
                "colour_rgb": list(o.colour_rgb),
                "near_mm": [round(v, 1) for v in o.near_mm],
                "centre_mm": [round(v, 1) for v in o.centre_mm],
                "size_mm": [round(v, 1) for v in o.size_mm],
                "edge_deg": None if o.edge_deg is None else round(o.edge_deg, 1),
                "edge_check_deg": None if o.edge_check_deg is None else round(o.edge_check_deg, 1),
            }
            for o in reading.objects
        ],
        "tags_px": None if reading.tags_px is None
        else {str(i): [[round(float(v), 1) for v in corner] for corner in c] for i, c in reading.tags_px.items()},
    }


def picture_lab(frame_bgr: np.ndarray) -> list[float]:
    """Average brightness and colour of a picture (OpenCV's Lab, each 0..255): a record of lighting and exposure."""
    return [round(float(v), 1) for v in cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)]


class EpisodeTableLog:
    """Records where every object is at the start of each episode, without ever delaying the control loop.

    `record` only hands the picture to a background thread and returns at once. That thread measures the
    objects, appends one line to `table_objects.jsonl` in the session folder and prints one line. If the
    table cannot be measured (no empty-table picture, a hidden tag, a moved camera) it says so once per
    cause and carries on: a missing measurement must never stop a session.
    """

    def __init__(self, session_dir: Path, say=print, reference_path: Path = EMPTY_TABLE_PICTURE) -> None:
        import queue
        import threading

        self.path = Path(session_dir) / "table_objects.jsonl"
        self._picture_dir = Path(session_dir) / "table"
        self._say = say
        self._said: set[str] = set()
        self._finder: TableFinder | None = None
        try:
            finder = TableFinder()
            if not Path(reference_path).exists():
                raise TableError("no empty-table picture (run: python scripts/table_check.py --set-empty)")
            finder.set_reference(cv2.imread(str(reference_path)))
            self._finder = finder
        except (TableError, OSError, ValueError) as err:
            self._say(f"Table positions will not be recorded: {err}")
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="table-log", daemon=True)
        self._thread.start()

    def record(self, episode_id: int, frame_bgr: np.ndarray, planned: dict | None = None) -> None:
        """`planned` is the spot the object was meant to be on, if a layout is in use; it is saved as given."""
        if self._finder is not None:
            self._queue.put((episode_id, frame_bgr, planned))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2.0)

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            episode_id, frame, planned = item
            try:
                # The untouched picture first, so it is kept even when the table cannot be measured: lighting and
                # the object's rotation are read from it later (the other picture has outlines drawn over it).
                self._picture_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(self._picture_dir / f"ep_{episode_id:04d}_start_raw.png"), frame)
                reading = self._finder.find(frame)
                entry = {"episode_id": episode_id, "picture_lab": picture_lab(frame), **reading_as_dict(reading)}
                if planned is not None:
                    entry["planned"] = planned
                with self.path.open("a") as handle:
                    handle.write(json.dumps(entry) + "\n")
                self._picture_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(self._picture_dir / f"ep_{episode_id:04d}_start.jpg"), self._finder.draw(frame, reading))
                where = ", ".join(f"{o.label} ({o.near_mm[0]:.0f}, {o.near_mm[1]:.0f})" for o in reading.objects)
                spot = f" [planned {planned['name']}, {planned['role']}]" if planned else ""
                self._say(f"Ep {episode_id} table: {where or 'no objects found'} mm{spot}")
            except Exception as err:  # noqa: BLE001 - a measurement must never stop the session
                cause = str(err)
                if cause not in self._said:
                    self._said.add(cause)
                    self._say(f"Ep {episode_id} table not measured: {cause}")
