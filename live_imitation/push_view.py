"""A 3D view of the follower, the leader's command and the push between them, for practising insertion.

What it shows, in the Rerun viewer:
  - the follower as it is (the SO-101 with the Paraflex gripper, from assets/so101_paraflex);
  - the leader's command as a blue ghost of the same arm: where the follower is being told to go;
  - the port's line, and an arrow at the gripper for the push the gap between ghost and arm produces,
    green when it is along the port's line, amber and red as it points away from it;
  - plots of how far the push points up/down and left/right of the port's line, and the elbow's current.

The control loop only copies 24 numbers into shared memory each tick (PushView.publish). The geometry and
the drawing happen in a child process, so the 20 Hz loop never waits on them.

The push direction is a guide, not a measurement: see live_imitation/arm_model.py for what it leaves out.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import struct
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

from live_imitation.arm_model import REPO, ArmModel, angles_off_axis, follower_calibration_path

CONFIG_PATH = REPO / "config" / "push_view.json"
ROWS, COLS = 4, 6                         # follower position, command, load %, current mA; six joints each
DATA_NBYTES = ROWS * COLS * 4
TOTAL_NBYTES = DATA_NBYTES + 8            # + tick counter (4 bytes) + spare
GOOD_DEG, FAIR_DEG = 10.0, 20.0           # push within this of the port's line: green, amber; beyond: red
MIN_PUSH = 0.25                           # pushes shorter than this are drawn grey: too weak to read a direction from
ARROW_M_PER_UNIT = 0.035                  # arrow length per unit of push (degrees of lead per metre of lever arm, in radians)
ARROW_MAX_M = 0.16
GHOST_RGBA = (55, 138, 221, 110)
GREEN, AMBER, RED, GREY = (29, 158, 117), (239, 159, 39), (226, 75, 74), (135, 135, 135)


def load_config(path: Path = CONFIG_PATH) -> dict:
    """The port's line: a level direction into the port and, when fitted, where the gripper is when seated."""
    if Path(path).is_file():
        return json.loads(Path(path).read_text())
    return {"axis": [1.0, 0.0, 0.0], "seated_tip_m": None, "source": "default: straight ahead of the base"}


def load_model(config: dict, calibration: Path | None) -> ArmModel:
    """The arm with this rig's calibration. `roll_offset_deg` in the config turns the drawn gripper about its
    own axis when the picture does not match the real one; it does not change the push."""
    model = ArmModel.load(calibration=calibration)
    model.offsets_deg[4] += float(config.get("roll_offset_deg", 0.0))
    return model


def push_colour(up_deg: float, left_deg: float, strength: float, forward: bool = True) -> tuple[int, int, int]:
    if strength < MIN_PUSH or not forward:
        return GREY
    off = float(np.hypot(up_deg, left_deg))
    return GREEN if off <= GOOD_DEG else AMBER if off <= FAIR_DEG else RED


def readout_text(up_deg: float, left_deg: float, strength: float, lead_deg: np.ndarray, ideal_deg: np.ndarray, elbow_a: float,
                 forward: bool = True) -> str:
    """The words beside the 3D view: which way the push is off, and what the leader should do about it."""
    if strength < MIN_PUSH:
        verdict = "No push yet"
    elif not forward:
        verdict = "Pulling back"
    else:
        ud = f"{abs(up_deg):.0f}° {'up' if up_deg > 0 else 'down'}"
        lr = f"{abs(left_deg):.0f}° {'left' if left_deg > 0 else 'right'}"
        off = float(np.hypot(up_deg, left_deg))
        verdict = "Straight" if off <= GOOD_DEG else f"Off the port's line: {ud}, {lr}"
    rows = "\n".join(f"| {name} | {lead_deg[i]:+.1f}° | {ideal_deg[i]:+.1f}° |"
                     for i, name in ((1, "shoulder lift"), (2, "elbow"), (3, "wrist flex")))
    return (f"# {verdict}\n\nElbow current {elbow_a:.2f} A\n\n"
            f"| joint | leader ahead by | straight push |\n|---|---|---|\n{rows}\n\n"
            "The right column is the straight push with the same largest lead as yours.")


class PushScene:
    """Draws one tick. Used by the live child process and by the replay of a recorded episode."""

    def __init__(self, model: ArmModel, config: dict):
        self.model = model
        self.axis = np.asarray(config["axis"], dtype=np.float64)
        self.axis /= np.linalg.norm(self.axis)
        self.seated = None if config.get("seated_tip_m") is None else np.asarray(config["seated_tip_m"], dtype=np.float64)

    def setup(self) -> None:
        import rerun as rr
        import rerun.blueprint as rrb

        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        for arm, tint in (("follower", None), ("leader", GHOST_RGBA)):
            for link, visuals in self.model.visuals.items():
                for i, vis in enumerate(visuals):
                    rr.log(f"world/{arm}/{link}/v{i}",
                           rr.Asset3D(path=vis.mesh, albedo_factor=tint if tint is not None else (*vis.rgb, 255)),
                           rr.Transform3D(translation=vis.position, mat3x3=vis.rotation, scale=vis.scale),
                           static=True)
        if self.seated is not None:
            rr.log("world/port/line", rr.LineStrips3D([[self.seated - 0.10 * self.axis, self.seated + 0.06 * self.axis]],
                                                      radii=0.0008, colors=[GREY]), static=True)
            rr.log("world/port/seated", rr.Points3D([self.seated], radii=0.004, colors=[GREY], labels=["seated"]), static=True)
        rr.send_blueprint(rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="world", name="Follower (solid) and leader's command (blue)"),
                rrb.Vertical(
                    rrb.TextDocumentView(origin="readout", name="Push"),
                    rrb.TimeSeriesView(origin="push/angle", name="Push off the port's line (degrees)"),
                    rrb.TimeSeriesView(origin="push/current", name="Elbow current (A)"),
                    row_shares=[2, 2, 1],
                ),
                column_shares=[3, 2],
            ),
            collapse_panels=True,
        ))

    def update(self, t_s: float, follower_q: np.ndarray, cmd_q: np.ndarray, loads_pct: np.ndarray, currents_ma: np.ndarray) -> dict:
        import rerun as rr

        rr.set_time("time", duration=float(t_s))
        for arm, q in (("follower", follower_q), ("leader", cmd_q)):
            for link, (rot, pos) in self.model.link_poses(q).items():
                if self.model.visuals.get(link):
                    rr.log(f"world/{arm}/{link}", rr.Transform3D(translation=pos, mat3x3=rot))
        lead = (np.asarray(cmd_q, dtype=np.float64) - np.asarray(follower_q, dtype=np.float64))[:5]
        push = self.model.push_direction(follower_q, lead)
        strength = float(np.linalg.norm(push))
        up_deg, left_deg = angles_off_axis(push, self.axis)
        forward = float(push @ self.axis) > 0.0          # pointing into the port, not out of it
        tip = self.model.tip(follower_q)
        length = min(ARROW_M_PER_UNIT * strength, ARROW_MAX_M)
        vector = push / strength * length if strength > 1e-9 else np.zeros(3)
        colour = push_colour(up_deg, left_deg, strength, forward)
        rr.log("world/push/yours", rr.Arrows3D(origins=[tip], vectors=[vector], radii=0.003, colors=[colour]))
        rr.log("world/push/straight", rr.Arrows3D(origins=[tip], vectors=[self.axis * max(length, 0.03)], radii=0.0012, colors=[GREY]))
        largest = float(np.abs(lead).max())
        ideal = self.model.lead_for_push(follower_q, self.axis, largest_deg=largest) if largest > 1e-6 else np.zeros(5)
        elbow_a = float(np.nan_to_num(currents_ma[2])) / 1000.0
        if strength >= MIN_PUSH and forward:
            rr.log("push/angle/up_down", rr.Scalars(up_deg))
            rr.log("push/angle/left_right", rr.Scalars(left_deg))
        rr.log("push/current/elbow", rr.Scalars(elbow_a))
        rr.log("readout", rr.TextDocument(readout_text(up_deg, left_deg, strength, lead, ideal, elbow_a, forward), media_type="text/markdown"))
        return {"up_deg": up_deg, "left_deg": left_deg, "strength": strength, "elbow_a": elbow_a, "forward": forward}


def _view_main(shm_name: str, stop_evt, config: dict, calibration: str | None) -> None:
    import rerun as rr

    shm = shared_memory.SharedMemory(name=shm_name)
    data = np.ndarray((ROWS, COLS), dtype=np.float32, buffer=shm.buf[:DATA_NBYTES])
    try:
        rr.init("push_view", spawn=True)
        scene = PushScene(load_model(config, Path(calibration) if calibration else None), config)
        scene.setup()
        last_seq, t0 = 0, time.perf_counter()
        while not stop_evt.is_set():
            seq = struct.unpack_from("<I", shm.buf, DATA_NBYTES)[0]
            if seq == last_seq:
                stop_evt.wait(0.005)
                continue
            row = data.copy()
            if struct.unpack_from("<I", shm.buf, DATA_NBYTES)[0] != seq:
                continue                      # the loop wrote while we copied: take the next one
            last_seq = seq
            scene.update(time.perf_counter() - t0, row[0], row[1], row[2], row[3])
    finally:
        shm.close()


class PushView:
    """Parent-side handle: publish(follower_q, cmd_q, loads_pct, currents_ma) once a tick. Returns at once."""

    def __init__(self, config: dict | None = None, calibration: Path | None = None):
        self._config = config if config is not None else load_config()
        cal = calibration if calibration is not None else follower_calibration_path()
        self._calibration = str(cal) if cal is not None else None
        self._ctx = mp.get_context("spawn")
        self._shm: shared_memory.SharedMemory | None = None
        self._data: np.ndarray | None = None
        self._stop_evt = None
        self._proc: mp.Process | None = None
        self._seq = 0

    def start(self) -> None:
        self._shm = shared_memory.SharedMemory(create=True, size=TOTAL_NBYTES)
        self._shm.buf[:TOTAL_NBYTES] = b"\x00" * TOTAL_NBYTES
        self._data = np.ndarray((ROWS, COLS), dtype=np.float32, buffer=self._shm.buf[:DATA_NBYTES])
        self._stop_evt = self._ctx.Event()
        self._proc = self._ctx.Process(target=_view_main, args=(self._shm.name, self._stop_evt, self._config, self._calibration),
                                       name="push-view", daemon=True)
        self._proc.start()

    def publish(self, follower_q: np.ndarray, cmd_q: np.ndarray, loads_pct: np.ndarray, currents_ma: np.ndarray) -> None:
        if self._data is None:
            return
        self._data[0], self._data[1], self._data[2], self._data[3] = follower_q, cmd_q, loads_pct, currents_ma
        self._seq += 1
        struct.pack_into("<I", self._shm.buf, DATA_NBYTES, self._seq)

    def close(self) -> None:
        if self._stop_evt is not None:
            self._stop_evt.set()
        if self._proc is not None and self._proc.is_alive():
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
        self._proc = None
        self._data = None
        if self._shm is not None:
            try:
                self._shm.close()
            finally:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
            self._shm = None


def fit_port(model: ArmModel, episodes: list[Path], push_ma: float = 400.0) -> dict:
    """The port's line from recorded insertions: where the gripper ends up, and the level direction it
    travelled while the elbow was pushing (more than `push_ma`). Uses every episode that has a push."""
    travels, ends = [], []
    for path in episodes:
        with np.load(path) as z:
            states, elbow = z["states"], np.nan_to_num(z["currents_ma"][:, 2])
        ticks = np.flatnonzero(elbow > push_ma)
        if len(ticks) < 5:
            continue
        start, end = model.tip(states[ticks[0]]), model.tip(states[ticks[-1]])
        if np.linalg.norm(end - start) >= 0.008:
            travels.append(end - start)
        ends.append(end)
    if not travels:
        raise SystemExit("no episode with a push of at least 8 mm: cannot find the port's line")
    level = np.median(np.array(travels), axis=0)
    level[2] = 0.0                                    # the port is level with the table
    level /= np.linalg.norm(level)
    rise = [float(np.degrees(np.arctan2(t[2], np.hypot(t[0], t[1])))) for t in travels]
    return {"axis": [round(float(v), 4) for v in level],
            "seated_tip_m": [round(float(v), 4) for v in np.median(np.array(ends), axis=0)],
            "episodes_used": len(travels),
            "travel_rise_deg_median": round(float(np.median(rise)), 1)}
