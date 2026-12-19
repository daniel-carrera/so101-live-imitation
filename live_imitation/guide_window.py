"""The placement guide as its own window, in its own process, for use during a live session.

The control loop only copies the overhead frame into shared memory (about 0.1 ms). Finding the object and
drawing happen in the child process, so the 20 Hz loop never waits on them. Keys pressed while this window
is in front are passed back the same way the network-view window passes them.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import struct
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

FRAME_SHAPE = (480, 640, 3)
FRAME_NBYTES = int(np.prod(FRAME_SHAPE))
HEADER_NBYTES = 8                      # frame counter (4 bytes), spot number (1), showing (1), spare (2)
TOTAL_NBYTES = FRAME_NBYTES + HEADER_NBYTES
PICTURE_SIZE = (1280, 720)             # every picture shown is exactly this size, so the window never resizes
PAUSED_TEXT = "Episode running: the guide is paused"


def render(finder, layout, frame_bgr: np.ndarray, spot_name: str) -> np.ndarray:
    """One guide picture for one overhead frame. Says why when the table cannot be measured."""
    import cv2

    from live_imitation.placement import draw_guide, guide
    from live_imitation.table_objects import TableError

    try:
        picture = draw_guide(frame_bgr, finder, layout, guide(layout, layout.spot(spot_name), finder.find(frame_bgr)))
    except TableError as err:
        picture = cv2.resize(frame_bgr, (960, 720), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(picture, (0, 0), (960, 52), (40, 40, 40), -1)
        cv2.putText(picture, f"cannot measure: {str(err)[:55]}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2, cv2.LINE_AA)
    # The crop follows the tags, whose detected corners move by a fraction of a pixel between frames, so the
    # drawn picture's height changes by a few pixels. Put it on a canvas of one fixed size.
    width, height = PICTURE_SIZE
    canvas = np.full((height, width, 3), 40, dtype=np.uint8)
    h, w = min(picture.shape[0], height), min(picture.shape[1], width)
    canvas[:h, :w] = picture[:h, :w]
    return canvas


def _guide_main(shm_name: str, stop_evt, key_q, layout_path: str, reference_path: str, title: str, headless_out: str | None) -> None:
    import cv2

    from live_imitation.placement import Layout
    from live_imitation.table_objects import TableFinder

    shm = shared_memory.SharedMemory(name=shm_name)
    buf = shm.buf
    frame_view = np.ndarray(FRAME_SHAPE, dtype=np.uint8, buffer=buf[:FRAME_NBYTES])
    layout = Layout.load(layout_path)
    finder = TableFinder()
    finder.set_reference(cv2.imread(reference_path))
    last_seq, picture, was_showing = -1, None, True
    try:
        while not stop_evt.is_set():
            seq = struct.unpack_from("<I", buf, FRAME_NBYTES)[0]
            showing = bool(buf[FRAME_NBYTES + 5])
            if showing and seq != last_seq and seq > 0:
                last_seq = seq
                spot = layout.spots[int(buf[FRAME_NBYTES + 4]) % len(layout.spots)]
                picture = render(finder, layout, frame_view.copy(), spot.name)
            elif not showing and was_showing and picture is not None:
                picture = (picture * 0.45).astype(np.uint8)          # dim the last picture while an episode runs
                cv2.rectangle(picture, (0, 0), (picture.shape[1], 52), (20, 20, 20), -1)
                cv2.putText(picture, PAUSED_TEXT, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2, cv2.LINE_AA)
            was_showing = showing
            if picture is not None:
                if headless_out:
                    cv2.imwrite(headless_out, picture)
                else:
                    cv2.imshow(title, picture)
            if headless_out:
                stop_evt.wait(0.02)
                continue
            raw_key = cv2.waitKey(25)
            if raw_key != -1:
                code = raw_key & 0xFF
                if code in (10, 13):
                    key_q.put("\n")
                elif 32 <= code < 127:
                    key_q.put(chr(code))
    finally:
        cv2.destroyAllWindows()
        shm.close()


class GuideWindow:
    """Parent-side handle: show(frame, spot_number) between episodes, pause() while one runs."""

    def __init__(self, layout_path: Path | str, reference_path: Path | str, title: str = "Placement guide", headless_out: str | None = None):
        self._args = (str(layout_path), str(reference_path), title, headless_out)
        self._ctx = mp.get_context("spawn")
        self._shm: shared_memory.SharedMemory | None = None
        self._frame_view: np.ndarray | None = None
        self._stop_evt = None
        self._key_q = None
        self._proc: mp.Process | None = None
        self._seq = 0

    def start(self) -> None:
        self._shm = shared_memory.SharedMemory(create=True, size=TOTAL_NBYTES)
        self._shm.buf[:TOTAL_NBYTES] = b"\x00" * TOTAL_NBYTES
        self._frame_view = np.ndarray(FRAME_SHAPE, dtype=np.uint8, buffer=self._shm.buf[:FRAME_NBYTES])
        self._stop_evt = self._ctx.Event()
        self._key_q = self._ctx.Queue()
        self._proc = self._ctx.Process(target=_guide_main, args=(self._shm.name, self._stop_evt, self._key_q, *self._args),
                                       name="placement-guide", daemon=True)
        self._proc.start()

    def show(self, frame_bgr: np.ndarray, spot_number: int) -> None:
        """Hand over the newest overhead frame and which spot to guide to. Returns at once."""
        if self._frame_view is None or frame_bgr.shape != FRAME_SHAPE:
            return
        np.copyto(self._frame_view, frame_bgr)
        buf = self._shm.buf
        buf[FRAME_NBYTES + 4] = int(spot_number) & 0xFF
        buf[FRAME_NBYTES + 5] = 1
        self._seq += 1
        struct.pack_into("<I", buf, FRAME_NBYTES, self._seq)

    def pause(self) -> None:
        if self._shm is not None:
            self._shm.buf[FRAME_NBYTES + 5] = 0

    def poll_keys(self) -> list[str]:
        keys: list[str] = []
        while self._key_q is not None:
            try:
                keys.append(self._key_q.get_nowait())
            except queue.Empty:
                break
        return keys

    def close(self) -> None:
        if self._stop_evt is not None:
            self._stop_evt.set()
        if self._proc is not None and self._proc.is_alive():
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
        self._proc = None
        self._frame_view = None
        if self._key_q is not None:
            self._key_q.close()
            self._key_q = None
        if self._shm is not None:
            try:
                self._shm.close()
            finally:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
            self._shm = None
