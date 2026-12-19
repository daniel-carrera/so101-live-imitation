"""Review an episode after it ends: replay it and mark, with the mouse, the stretches worth learning from.

Like trimming a video: move the mouse along the timeline to replay, drag to mark a stretch (green), drag with
the right button (or with shift held) to unmark, ENTER to confirm. Only the network's driving can be marked or
unmarked: the person's own driving stays as it opened (marked, unless it ran into a failed ending).
What comes out is one flag per tick: learn from this tick, or not.

Three parts, so that the first two can be tested without a screen:
    ReviewState    what is marked, where the playhead is, what a mouse or key event does to them
    draw()         one picture of the window for a state
    ReviewWindow   a window in its own process, so the 20 Hz control loop never waits on it

Nothing here touches the arm or the network.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory

import numpy as np

# Window layout, in pixels.
WIDTH, HEIGHT = 1000, 690
VIEW, VIEW_Y, VIEW_X = 440, 56, (40, 520)          # two square camera views
LANE_X0, LANE_X1 = 40, 960                         # the timeline spans this width
LANES = {"drove": 520, "holding": 556, "learn": 592}   # top edge of each lane
LANE_H = {"drove": 22, "holding": 14, "learn": 40}
TIMELINE_Y0, TIMELINE_Y1 = 508, 640                # mouse events between these rows act on the timeline

# Colours (BGR).
BG, INK, DIM = (32, 32, 32), (235, 235, 235), (150, 150, 150)
YOU, NETWORK, HOLDING, LEARN, UNMARK, PLAYHEAD = (224, 125, 37), (90, 90, 90), (172, 127, 238), (148, 184, 0), (60, 60, 230), (255, 255, 255)

# Mouse events and flags, as OpenCV numbers them (kept here so the state needs no OpenCV).
MOVE, L_DOWN, R_DOWN, L_UP, R_UP, FLAG_SHIFT = 0, 1, 2, 4, 5, 16
ENTER_KEYS, LEFT_KEYS, RIGHT_KEYS = (10, 13), (2, 63234, ord(",")), (3, 63235, ord("."))


@dataclass
class ReviewState:
    human: np.ndarray                       # uint8 (T,) the person drove this tick
    learn: np.ndarray                       # uint8 (T,) learn from this tick: edited here
    holding: np.ndarray | None = None       # uint8 (T,) the gripper had hold of something (shown only)
    hz: float = 20.0
    tick: int = 0                           # the playhead
    playing: bool = False
    drag_from: int | None = None            # tick where the current drag started
    drag_marks: bool = True                 # the current drag marks (True) or unmarks (False)
    done: bool = False
    start: np.ndarray = field(init=False)   # the marks as they were when the review opened

    def __post_init__(self) -> None:
        self.human = np.asarray(self.human, dtype=np.uint8)
        self.learn = np.asarray(self.learn, dtype=np.uint8).copy()
        self.start = self.learn.copy()

    def __len__(self) -> int:
        return len(self.human)

    def tick_at(self, x: float) -> int:
        """The tick under a horizontal pixel position, clamped to the episode."""
        n = len(self)
        return int(np.clip((x - LANE_X0) / (LANE_X1 - LANE_X0) * n, 0, max(0, n - 1)))

    def x_of(self, tick: float) -> int:
        return int(round(LANE_X0 + (LANE_X1 - LANE_X0) * tick / max(1, len(self))))

    def drag_range(self) -> tuple[int, int] | None:
        """First and last tick of the stretch being dragged over, or None."""
        if self.drag_from is None:
            return None
        return min(self.drag_from, self.tick), max(self.drag_from, self.tick)

    def on_mouse(self, event: int, x: int, y: int, flags: int = 0) -> None:
        on_timeline = TIMELINE_Y0 <= y <= TIMELINE_Y1
        if event in (L_DOWN, R_DOWN) and on_timeline:
            self.tick = self.drag_from = self.tick_at(x)
            self.drag_marks = event == L_DOWN and not flags & FLAG_SHIFT
            self.playing = False
        elif event == MOVE and (self.drag_from is not None or on_timeline):
            self.tick = self.tick_at(x)          # moving along the timeline replays the episode
            self.playing = False
        elif event in (L_UP, R_UP) and self.drag_from is not None:
            self.tick = self.tick_at(x)
            first, last = self.drag_range()
            if last > first:                     # a click without a drag only moves the playhead
                self._set(slice(first, last + 1), self.drag_marks)
            self.drag_from = None

    def on_key(self, code: int) -> None:
        if code in ENTER_KEYS:
            self.done = True
        elif code == ord(" "):
            self.playing = not self.playing
            if self.playing and self.tick >= len(self) - 1:
                self.tick = 0
        elif code in LEFT_KEYS or code in RIGHT_KEYS:
            self.playing = False
            self.tick = int(np.clip(self.tick + (1 if code in RIGHT_KEYS else -1), 0, len(self) - 1))
        elif code in (ord("r"), ord("R")):
            self.learn = self.start.copy()       # back to how it opened
        elif code in (ord("a"), ord("A")):
            self._set(slice(None), True)
        elif code in (ord("x"), ord("X")):
            self._set(slice(None), False)

    def _set(self, ticks: slice, on: bool) -> None:
        """Mark or unmark the network's driving in a stretch. The person's own driving is never changed."""
        self.learn[ticks] = np.where(self.human[ticks] == 1, self.start[ticks], 1 if on else 0)

    def advance(self) -> None:
        """One step of playback."""
        if self.playing:
            self.tick += 1
            if self.tick >= len(self) - 1:
                self.tick, self.playing = len(self) - 1, False

    def seconds(self, flags: np.ndarray) -> float:
        return round(float(np.sum(flags)) / self.hz, 1)


def stretches(flags: np.ndarray) -> list[tuple[int, int]]:
    """(first tick, last tick) of each run of ones."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=np.int8), [0]])))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def draw(state: ReviewState, images: np.ndarray, label: str = "") -> np.ndarray:
    """The review window for this state: both camera views at the playhead, and the timeline. BGR."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    pic = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    for view, x0 in enumerate(VIEW_X):
        frame = cv2.cvtColor(images[state.tick, view], cv2.COLOR_RGB2BGR)
        pic[VIEW_Y:VIEW_Y + VIEW, x0:x0 + VIEW] = cv2.resize(frame, (VIEW, VIEW), interpolation=cv2.INTER_NEAREST)
    who = "you drove" if state.human[state.tick] else "the network drove"
    cv2.putText(pic, f"{label}   {state.tick / state.hz:5.1f} s of {len(state) / state.hz:.1f} s   {who}", (40, 36), font, 0.7, INK, 2, cv2.LINE_AA)

    def lane(name: str, flags: np.ndarray | None, colour, base=None) -> None:
        y0, y1 = LANES[name], LANES[name] + LANE_H[name]
        if base is not None:
            cv2.rectangle(pic, (LANE_X0, y0), (LANE_X1, y1), base, -1)
        for first, last in stretches(flags) if flags is not None else []:
            cv2.rectangle(pic, (state.x_of(first), y0), (max(state.x_of(last + 1), state.x_of(first) + 1), y1), colour, -1)

    lane("drove", state.human, YOU, base=NETWORK)
    if state.holding is not None:
        lane("holding", state.holding, HOLDING, base=(48, 48, 48))
    lane("learn", state.learn, LEARN, base=(48, 48, 48))
    if state.drag_range() is not None:                       # the stretch being dragged over, before it is applied
        first, last = state.drag_range()
        y0 = LANES["learn"]
        cv2.rectangle(pic, (state.x_of(first), y0), (state.x_of(last + 1), y0 + LANE_H["learn"]), LEARN if state.drag_marks else UNMARK, 2)

    x = state.x_of(state.tick + 0.5)
    cv2.line(pic, (x, TIMELINE_Y0), (x, LANES["learn"] + LANE_H["learn"] + 6), PLAYHEAD, 2)
    cv2.putText(pic, "blue: you drove (always kept)    grey: the network drove" + ("    pink: holding the cube" if state.holding is not None else ""),
                (40, 512), font, 0.45, DIM, 1, cv2.LINE_AA)
    cv2.putText(pic, f"green: learn from this ({state.seconds(state.learn)} s; {state.seconds(state.learn & (1 - state.human))} s of it the network's)",
                (40, 656), font, 0.5, INK, 1, cv2.LINE_AA)
    cv2.putText(pic, "move = replay   drag = mark   right-drag or shift-drag = unmark   x = unmark all   SPACE = play   r = reset   ENTER = done",
                (40, 678), font, 0.45, DIM, 1, cv2.LINE_AA)
    return pic


def review_here(images: np.ndarray, human: np.ndarray, learn: np.ndarray, holding: np.ndarray | None = None,
                label: str = "", hz: float = 20.0, title: str = "Review episode") -> tuple[np.ndarray, float]:
    """Run one review in this process's own window. Returns (learn flags, seconds the review took)."""
    import cv2

    state = ReviewState(human, learn, holding, hz)
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, lambda event, x, y, flags, _: state.on_mouse(event, x, y, flags))
    t0 = time.perf_counter()
    while not state.done:
        cv2.imshow(title, draw(state, images, label))
        code = cv2.waitKeyEx(25)                 # 25 ms a step: playback runs at twice real time
        if code != -1:
            state.on_key(code if code > 255 else code & 0xFF)
        state.advance()
    cv2.destroyWindow(title)
    cv2.waitKey(1)
    return state.learn, round(time.perf_counter() - t0, 1)


def _window_main(jobs, results, stop_evt) -> None:
    while not stop_evt.is_set():
        try:
            job = jobs.get(timeout=0.1)
        except queue.Empty:
            continue
        shm = shared_memory.SharedMemory(name=job["shm"])
        try:
            images = np.ndarray(job["shape"], dtype=np.uint8, buffer=shm.buf)
            learn, seconds = review_here(images, job["human"], job["learn"], job["holding"], job["label"], job["hz"])
            results.put({"id": job["id"], "learn": learn, "seconds": seconds})
        finally:
            shm.close()


class ReviewWindow:
    """Parent-side handle. start() once; review(...) hands over an episode and returns at once; poll() gives
    the result when the person has confirmed. The window lives in its own process."""

    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._jobs = self._results = self._stop = self._proc = None
        self._shm: shared_memory.SharedMemory | None = None

    def start(self) -> None:
        self._jobs, self._results, self._stop = self._ctx.Queue(), self._ctx.Queue(), self._ctx.Event()
        self._proc = self._ctx.Process(target=_window_main, args=(self._jobs, self._results, self._stop), name="episode-review", daemon=True)
        self._proc.start()

    def review(self, job_id: int, images: np.ndarray, human: np.ndarray, learn: np.ndarray, holding: np.ndarray | None = None,
               label: str = "", hz: float = 20.0) -> None:
        """Copies the episode's pictures into shared memory (tens of ms for a 30 s episode: call it off the control loop)."""
        self._release()
        self._shm = shared_memory.SharedMemory(create=True, size=max(1, images.nbytes))
        np.copyto(np.ndarray(images.shape, dtype=np.uint8, buffer=self._shm.buf), images)
        self._jobs.put({"id": job_id, "shm": self._shm.name, "shape": images.shape, "human": np.asarray(human), "learn": np.asarray(learn),
                        "holding": holding, "label": label, "hz": hz})

    def poll(self) -> dict | None:
        """{"id", "learn", "seconds"} once the person pressed ENTER, else None."""
        try:
            result = self._results.get_nowait()
        except (queue.Empty, AttributeError):
            return None
        self._release()
        return result

    def _release(self) -> None:
        if self._shm is not None:
            self._shm.close()
            self._shm.unlink()
            self._shm = None

    def close(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._proc is not None:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
        self._release()
