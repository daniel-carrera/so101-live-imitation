#!/usr/bin/env python3
"""The episode review: what mouse and key events do to the marks. No window is opened."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.trimmer import (
    FLAG_SHIFT, HEIGHT, L_DOWN, L_UP, LANE_X0, LANE_X1, MOVE, R_DOWN, R_UP, WIDTH, ReviewState, draw, stretches,
)

Y = 600          # a row on the timeline
N = 200          # a 10 s episode


def state() -> ReviewState:
    human = np.zeros(N, np.uint8)
    human[80:120] = 1                       # the person drove from 4 s to 6 s
    return ReviewState(human, human.copy())


def x(tick: float) -> int:                  # the middle of a tick's column on screen
    return int(LANE_X0 + (LANE_X1 - LANE_X0) * (tick + 0.5) / N)


def drag(s: ReviewState, a: int, b: int, right: bool = False, flags: int = 0) -> None:
    s.on_mouse(R_DOWN if right else L_DOWN, x(a), Y, flags)
    s.on_mouse(MOVE, x((a + b) // 2), Y, flags)
    s.on_mouse(R_UP if right else L_UP, x(b), Y, flags)


def test_opens_with_the_persons_driving_marked():
    s = state()
    assert stretches(s.learn) == [(80, 119)] and s.seconds(s.learn) == 2.0 and not s.done


def test_pixels_map_to_ticks_and_back():
    s = state()
    assert s.tick_at(LANE_X0) == 0 and s.tick_at(LANE_X1) == N - 1 and s.tick_at(-50) == 0 and s.tick_at(5000) == N - 1
    assert all(s.tick_at(x(t)) == t for t in (0, 1, 57, 199))


def test_moving_along_the_timeline_replays_without_marking():
    s = state()
    s.on_mouse(MOVE, x(150), Y)
    assert s.tick == 150 and stretches(s.learn) == [(80, 119)]
    s.on_mouse(MOVE, x(20), 200)            # over the camera views: the playhead stays
    assert s.tick == 150


def test_dragging_marks_a_stretch_in_either_direction():
    s = state()
    drag(s, 10, 40)
    assert stretches(s.learn) == [(10, 40), (80, 119)]
    drag(s, 170, 150)                       # right to left
    assert stretches(s.learn) == [(10, 40), (80, 119), (150, 170)]
    drag(s, 60, 90)                         # runs into the person's stretch: they join
    assert stretches(s.learn) == [(10, 40), (60, 119), (150, 170)]


def test_right_drag_or_shift_drag_unmarks_the_networks_driving_only():
    s = state()
    drag(s, 10, 60)
    drag(s, 30, 40, right=True)
    assert stretches(s.learn) == [(10, 29), (41, 60), (80, 119)]
    drag(s, 50, 130, flags=FLAG_SHIFT)       # across the person's stretch: it stays
    assert stretches(s.learn) == [(10, 29), (41, 49), (80, 119)]


def test_the_persons_driving_cannot_be_changed():
    s = state()
    drag(s, 0, 199, right=True)
    assert stretches(s.learn) == [(80, 119)]
    s.on_key(ord("x"))
    assert stretches(s.learn) == [(80, 119)]
    # A failed episode opens with the takeover that ran into the failure left out: it cannot be marked back in.
    human = np.zeros(N, np.uint8)
    human[150:] = 1
    failed = ReviewState(human, np.zeros(N, np.uint8))
    drag(failed, 100, 199)
    failed.on_key(ord("a"))
    assert stretches(failed.learn) == [(0, 149)]


def test_a_click_only_moves_the_playhead():
    s = state()
    s.on_mouse(L_DOWN, x(30), Y)
    s.on_mouse(L_UP, x(30), Y)
    assert s.tick == 30 and stretches(s.learn) == [(80, 119)] and s.drag_from is None


def test_a_drag_may_end_off_the_timeline_but_not_start_off_it():
    s = state()
    s.on_mouse(L_DOWN, x(10), Y)
    s.on_mouse(L_UP, x(40), 100)            # released over the camera views
    assert stretches(s.learn) == [(10, 40), (80, 119)]
    s.on_mouse(L_DOWN, x(150), 100)         # pressed over the camera views: nothing starts
    s.on_mouse(L_UP, x(180), Y)
    assert stretches(s.learn) == [(10, 40), (80, 119)]


def test_keys():
    s = state()
    drag(s, 10, 40)
    s.on_key(ord("r"))
    assert stretches(s.learn) == [(80, 119)]                                # back to how it opened
    s.on_key(ord("a"))
    assert s.learn.all()
    s.on_key(ord("x"))
    assert stretches(s.learn) == [(80, 119)]
    s.tick = 5
    s.on_key(63235), s.on_key(ord("."))
    assert s.tick == 7
    s.on_key(63234)
    assert s.tick == 6
    s.on_key(13)
    assert s.done


def test_playback_runs_to_the_end_and_stops():
    s = state()
    s.tick = N - 3
    s.on_key(ord(" "))
    for _ in range(5):
        s.advance()
    assert s.tick == N - 1 and not s.playing
    s.on_key(ord(" "))                      # play again from the end: starts over
    assert s.tick == 0 and s.playing
    s.on_mouse(MOVE, x(50), Y)              # touching the timeline pauses
    assert not s.playing and s.tick == 50


def test_the_picture_is_drawn_for_any_state():
    s = state()
    s.holding = np.zeros(N, np.uint8)
    s.holding[60:150] = 1
    images = np.random.default_rng(0).integers(0, 255, (N, 2, 140, 140, 3), dtype=np.uint8)
    drag(s, 10, 40)
    s.on_mouse(L_DOWN, x(150), Y)
    s.on_mouse(MOVE, x(190), Y)             # mid-drag
    pic = draw(s, images, "test ep 3")
    assert pic.shape == (HEIGHT, WIDTH, 3) and pic.dtype == np.uint8
    green = (pic[612, :, 0] == 148) & (pic[612, :, 1] == 184) & (pic[612, :, 2] == 0)     # a row through the "learn from" lane
    assert green[x(20)] and green[x(100)] and not green[x(60)] and not green[x(130)]
    if "--keep" in sys.argv:
        import cv2
        cv2.imwrite(sys.argv[sys.argv.index("--keep") + 1], pic)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all trimmer tests passed")
