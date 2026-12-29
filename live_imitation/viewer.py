"""Zero-jitter isolated camera viewer showing the exact 140x140 crops DINOv2 sees.

Architecture:
  - Main 20 Hz control thread writes the latest uint8 (2, 140, 140, 3) RGB pair (~117 KB)
    + two short UTF-8 HUD lines into a POSIX SharedMemory block (~0.003 ms memcpy).
  - A spawned child process reads SharedMemory at ~30 Hz, upscales both crops side-by-side
    (420x420 each via INTER_LINEAR), draws a colored mode border + 2-line HUD, and runs
    macOS AppKit/cv2.imshow completely isolated from the real-time robot control thread.
  - Any keypress made while focused on the camera window (even in full screen!) is pushed
    back to the main loop via a non-blocking multiprocessing.Queue (`poll_keys()`).
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory
import queue
import struct

import numpy as np

IMG_SHAPE = (3, 140, 140, 3)          # front, wrist, and an optional third view that is only shown
IMG_NBYTES = int(np.prod(IMG_SHAPE))  # 176,400 bytes
LINE_NBYTES = 250
META_NBYTES = 5 + LINE_NBYTES * 2     # 4-byte seq + 1-byte mode + line1 + line2
TOTAL_NBYTES = IMG_NBYTES + META_NBYTES

MODE_STANDBY = 0
MODE_AUTO = 1
MODE_SYNCING = 2
MODE_SYNCED = 3
MODE_HUMAN = 4

# BGR colors for cv2 border & banner accent
_MODE_STYLE = {
    MODE_STANDBY: ((110, 110, 115), "STANDBY"),
    MODE_AUTO: ((60, 195, 75), "AUTO [h=0]"),
    MODE_SYNCING: ((40, 195, 240), "SYNCING..."),
    MODE_SYNCED: ((235, 215, 45), "SYNCED! SAY GO"),
    MODE_HUMAN: ((55, 65, 240), "HUMAN [h=1]"),
}


def _viewer_main(shm_name: str, stop_evt, key_q, tile_px: int, title: str, tiles: int = 2) -> None:
    import cv2

    shm = shared_memory.SharedMemory(name=shm_name)
    buf = shm.buf
    img_view = np.ndarray(IMG_SHAPE, dtype=np.uint8, buffer=buf[:IMG_NBYTES])
    last_seq = -1
    canvas = None

    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, tile_px * tiles + 4 * (tiles - 1) + 16, tile_px + 84)

        while not stop_evt.is_set():
            seq = struct.unpack_from("<I", buf, IMG_NBYTES)[0]
            if seq != last_seq and seq > 0:
                last_seq = seq
                pair_rgb = img_view.copy()
                mode = int(buf[IMG_NBYTES + 4])
                o1 = IMG_NBYTES + 5
                o2 = o1 + LINE_NBYTES
                line1 = bytes(buf[o1:o2]).split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                line2 = bytes(buf[o2 : o2 + LINE_NBYTES]).split(b"\x00", 1)[0].decode("utf-8", errors="ignore")

                sep = np.full((tile_px, 4, 3), 30, dtype=np.uint8)
                parts = []
                for k, lbl in enumerate(("FRONT 140x140", "WRIST 140x140", "THIRD (not in network)")[:tiles]):
                    bgr = cv2.cvtColor(pair_rgb[k], cv2.COLOR_RGB2BGR)
                    img = cv2.resize(bgr, (tile_px, tile_px), interpolation=cv2.INTER_LINEAR)
                    cv2.rectangle(img, (0, 0), (170, 22), (20, 20, 24), -1)
                    cv2.putText(img, lbl, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1, cv2.LINE_AA)
                    parts += [img, sep]
                body = np.hstack(parts[:-1])

                color, fallback_lbl = _MODE_STYLE.get(mode, ((120, 120, 120), "LIVE"))
                header_h = 56
                header = np.full((header_h, body.shape[1], 3), (22, 22, 26), dtype=np.uint8)
                cv2.rectangle(header, (0, 0), (14, header_h), color, -1)
                cv2.putText(
                    header,
                    (line1 or fallback_lbl)[:95],
                    (22, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (248, 248, 250),
                    1,
                    cv2.LINE_AA,
                )
                if line2:
                    line2 = line2[:160]
                    room = header.shape[1] - 30   # shrink the status line's type until it fits the window
                    scale2 = min(0.46, 0.46 * room / max(1, cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0]))
                    cv2.putText(
                        header,
                        line2,
                        (22, 46),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        scale2,
                        (185, 195, 205),
                        1,
                        cv2.LINE_AA,
                    )
                combined = np.vstack((header, body))
                canvas = cv2.copyMakeBorder(
                    combined, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=color
                )

            if canvas is not None:
                cv2.imshow(title, canvas)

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


class NetViewDisplay:
    """Parent-side handle to the isolated 140x140 side-by-side network viewer."""

    def __init__(self, tile_px: int = 420, title: str = "SO-101 Live Imitation — Network View (140x140)", tiles: int = 2):
        self.tile_px = int(tile_px)
        self.tiles = int(tiles)       # 2 = what the network sees; 3 adds a view that is only shown
        self.title = title
        self._ctx = mp.get_context("spawn")
        self._shm: shared_memory.SharedMemory | None = None
        self._img_view: np.ndarray | None = None
        self._stop_evt = None
        self._key_q = None
        self._proc: mp.Process | None = None
        self._seq = 0

    def start(self) -> None:
        self._shm = shared_memory.SharedMemory(create=True, size=TOTAL_NBYTES)
        try:
            self._shm.buf[:TOTAL_NBYTES] = b"\x00" * TOTAL_NBYTES
            self._img_view = np.ndarray(IMG_SHAPE, dtype=np.uint8, buffer=self._shm.buf[:IMG_NBYTES])
            self._stop_evt = self._ctx.Event()
            self._key_q = self._ctx.Queue()
            self._proc = self._ctx.Process(
                target=_viewer_main,
                args=(self._shm.name, self._stop_evt, self._key_q, self.tile_px, self.title, self.tiles),
                name="net-view-display",
                daemon=True,
            )
            self._proc.start()
        except Exception:
            self.close()
            raise

    def publish(self, pair_rgb: np.ndarray, mode: int, banner: str, telemetry: str = "",
                third: np.ndarray | None = None) -> None:
        """Non-blocking ~0.003 ms copy of 140x140 RGB pair + 2-line HUD into shared memory."""
        if self._shm is None or self._img_view is None:
            return
        self._img_view[:2] = pair_rgb
        if third is not None:
            self._img_view[2] = third
        buf = self._shm.buf
        buf[IMG_NBYTES + 4] = int(mode) & 0xFF

        o1 = IMG_NBYTES + 5
        b1 = banner.encode("utf-8", errors="ignore")[: LINE_NBYTES - 1]
        buf[o1 : o1 + len(b1)] = b1
        buf[o1 + len(b1) : o1 + LINE_NBYTES] = b"\x00" * (LINE_NBYTES - len(b1))

        o2 = o1 + LINE_NBYTES
        b2 = telemetry.encode("utf-8", errors="ignore")[: LINE_NBYTES - 1]
        buf[o2 : o2 + len(b2)] = b2
        buf[o2 + len(b2) : o2 + LINE_NBYTES] = b"\x00" * (LINE_NBYTES - len(b2))

        self._seq += 1
        struct.pack_into("<I", buf, IMG_NBYTES, self._seq)

    def poll_keys(self) -> list[str]:
        """Drain any keypresses sent while the user is focused on the camera window."""
        if self._key_q is None:
            return []
        keys: list[str] = []
        while True:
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
        self._img_view = None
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
