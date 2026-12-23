"""Guiding an object onto a planned spot: where it should go, where it is, and how far to move it.

A layout (config/layouts/*.json) lists named spots as the object's centre in table millimetres, each for
practice or for test only. The object finder reports an object's point nearest the camera, which is on the
table surface and exact. For an object sitting square to the grid that point is half its size in front of
its centre, so the guide compares it with the spot's centre moved the same half-size toward the camera.

Nothing here moves the arm. It reads pictures and draws on copies of them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from live_imitation.table_objects import TableFinder, TableObject, TableReading

GREEN, AMBER, BLUE, WHITE, DARK = (80, 200, 80), (0, 170, 255), (200, 120, 30), (255, 255, 255), (40, 40, 40)


@dataclass(frozen=True)
class Spot:
    name: str
    centre_mm: tuple[float, float]
    role: str  # "practice" or "test"


@dataclass(frozen=True)
class Goal:
    """Where the object is meant to end up: a rectangle on the table, such as a tray."""
    name: str
    centre_mm: tuple[float, float]
    size_mm: tuple[float, float]     # extent along table x and y

    def distance_mm(self, point_mm: tuple[float, float]) -> float:
        """How far a point is outside the rectangle (0 when it is inside or on the edge)."""
        dx = max(abs(point_mm[0] - self.centre_mm[0]) - self.size_mm[0] / 2, 0.0)
        dy = max(abs(point_mm[1] - self.centre_mm[1]) - self.size_mm[1] / 2, 0.0)
        return float(np.hypot(dx, dy))


@dataclass(frozen=True)
class Layout:
    name: str
    object_label: str
    object_size_mm: float
    tolerance_mm: float
    spots: tuple[Spot, ...]
    goals: tuple[Goal, ...] = ()
    task: dict = field(default_factory=dict)   # how success is judged: {"success": <rule name>, ...}; see evaluation.py

    @classmethod
    def load(cls, path: Path | str) -> Layout:
        d = json.loads(Path(path).read_text())
        spots = tuple(Spot(s["name"], (float(s["centre_mm"][0]), float(s["centre_mm"][1])), s["role"]) for s in d["spots"])
        goals = tuple(
            Goal(g["name"], (float(g["centre_mm"][0]), float(g["centre_mm"][1])), (float(g["size_mm"][0]), float(g["size_mm"][1])))
            for g in d.get("goals", [])
        )
        return cls(d["name"], d["object"], float(d["object_size_mm"]), float(d["tolerance_mm"]), spots, goals, dict(d.get("task", {})))

    def goal(self, name: str) -> Goal:
        return next(g for g in self.goals if g.name == name)

    def spot(self, name: str) -> Spot:
        return next(s for s in self.spots if s.name == name)


class SpotPlan:
    """Which spot comes next. Practice spots come round in turn; any spot can be picked by hand for one episode.

    A layout may also hold 'live' spots: positions used once each, in file order, after the practice spots have had
    their turn (the demonstrations). When the list runs out it starts again at the first live spot, not at the
    practice spots. Without live spots the practice spots simply come round again.
    """

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self._practice = [i for i, s in enumerate(layout.spots) if s.role == "practice"] or list(range(len(layout.spots)))
        live = [i for i, s in enumerate(layout.spots) if s.role == "live"]
        self._again_from = len(self._practice) if live else 0   # where the turn goes back to when the list ends
        self._practice += live
        self._turn = 0                       # whose turn it is among the practice spots
        self._picked: int | None = None      # a spot picked by hand, used for one episode

    @property
    def number(self) -> int:
        return self._picked if self._picked is not None else self._practice[self._turn]

    @property
    def spot(self) -> Spot:
        return self.layout.spots[self.number]

    def step(self, by: int) -> Spot:
        """Pick the next (+1) or previous (-1) spot in the layout's own order, test spots included."""
        number = (self.number + by) % len(self.layout.spots)
        if number in self._practice:
            self._turn, self._picked = self._practice.index(number), None
        else:
            self._picked = number
        return self.spot

    def episode_done(self) -> Spot:
        """Move on. A hand-picked test spot does not use up a practice spot's turn."""
        if self._picked is not None:
            self._picked = None
        else:
            self._turn = self._turn + 1 if self._turn + 1 < len(self._practice) else self._again_from
        return self.spot


@dataclass(frozen=True)
class Guidance:
    spot: Spot
    found: TableObject | None   # the layout's object, or None when it is not on the table
    right_mm: float             # how far the object must move: + to the right of the picture, - to the left
    away_mm: float              # + away from the arm (up the picture), - toward the arm
    off_mm: float               # straight-line distance left to go
    on_target: bool

    def text(self) -> str:
        if self.found is None:
            return f"{self.spot.name} ({self.spot.role}): object not seen on the table"
        if self.on_target:
            return f"{self.spot.name} ({self.spot.role}): on target, {self.off_mm:.0f} mm off"
        parts = []
        if abs(self.right_mm) >= 1:
            parts.append(f"{abs(self.right_mm):.0f} mm {'right' if self.right_mm > 0 else 'left'}")
        if abs(self.away_mm) >= 1:
            parts.append(f"{abs(self.away_mm):.0f} mm {'away from the arm' if self.away_mm > 0 else 'toward the arm'}")
        return f"{self.spot.name} ({self.spot.role}): move {' and '.join(parts)}"


def guide(layout: Layout, spot: Spot, reading: TableReading) -> Guidance:
    # A hand in the picture is also "something that changed" and can share the object's colour name.
    # The object is the smallest thing of that colour: a hand or a hand holding the object is larger.
    matches = [o for o in reading.objects if o.label.split("-")[0] == layout.object_label]
    found = min(matches, key=lambda o: o.size_mm[0] * o.size_mm[1], default=None)
    if found is None:
        return Guidance(spot, None, 0.0, 0.0, float("inf"), False)
    half = layout.object_size_mm / 2
    right = spot.centre_mm[0] - found.near_mm[0]
    away = (spot.centre_mm[1] - half) - found.near_mm[1]
    off = float(np.hypot(right, away))
    return Guidance(spot, found, right, away, off, off <= layout.tolerance_mm)


# The part of the table the guide shows, in table mm (x0, x1, y0, y1): the grid with a margin, and the tray.
VIEW_MM = (-45.0, 255.0, -25.0, 185.0)


def draw_guide(frame_bgr: np.ndarray, finder: TableFinder, layout: Layout, guidance: Guidance, width: int = 1280) -> np.ndarray:
    """The overhead picture cropped to the working area and enlarged, with the target, the object and the move to make."""
    px_to_mm, _, _ = finder.solve(frame_bgr)
    mm_to_px = np.linalg.inv(px_to_mm)
    x0, x1, y0, y1 = VIEW_MM
    corners = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), mm_to_px)[0]
    left, top = np.floor(corners.min(axis=0)).astype(int).clip(0)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int)
    right, bottom = min(right, frame_bgr.shape[1]), min(bottom, frame_bgr.shape[0])
    zoom = width / (right - left)
    picture = cv2.resize(frame_bgr[top:bottom, left:right], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    shift = np.float32([left, top])
    to_px = lambda pts: ((cv2.perspectiveTransform(np.float32([pts]), mm_to_px)[0] - shift) * zoom).astype(np.int32)  # noqa: E731
    half = layout.object_size_mm / 2
    square = lambda c: to_px([[c[0] - half, c[1] - half], [c[0] + half, c[1] - half], [c[0] + half, c[1] + half], [c[0] - half, c[1] + half]])  # noqa: E731

    for spot in layout.spots:                               # every spot, faint: where the object's base would sit
        if spot.name != guidance.spot.name and spot.role != "live":   # live spots are many: only the current one is drawn
            cv2.polylines(picture, [square(spot.centre_mm)], True, BLUE if spot.role == "test" else (150, 150, 150), 1, cv2.LINE_AA)
    colour = GREEN if guidance.on_target else AMBER
    target = square(guidance.spot.centre_mm)
    overlay = picture.copy()
    cv2.fillPoly(overlay, [target], colour)
    picture = cv2.addWeighted(overlay, 0.35, picture, 0.65, 0)
    cv2.polylines(picture, [target], True, colour, 2, cv2.LINE_AA)
    for spot in layout.spots:                               # names sit above each square
        if spot.role == "live" and spot.name != guidance.spot.name:
            continue
        corner = square(spot.centre_mm)[3]
        tint = colour if spot.name == guidance.spot.name else (BLUE if spot.role == "test" else (120, 120, 120))
        cv2.putText(picture, spot.name, (int(corner[0]) + 2, int(corner[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, tint, 2, cv2.LINE_AA)

    if guidance.found is not None:
        cv2.polylines(picture, [((guidance.found.outline_px - shift) * zoom).astype(np.int32)], True, WHITE, 2, cv2.LINE_AA)
        start = tuple(int(v) for v in to_px([guidance.found.near_mm])[0])
        end = tuple(int(v) for v in to_px([[guidance.spot.centre_mm[0], guidance.spot.centre_mm[1] - half]])[0])
        if not guidance.on_target:
            cv2.arrowedLine(picture, start, end, colour, 3, cv2.LINE_AA, tipLength=0.12)
        cv2.circle(picture, start, 7, WHITE, -1)

    cv2.rectangle(picture, (0, 0), (picture.shape[1], 52), DARK, -1)
    cv2.putText(picture, guidance.text(), (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
    return picture
