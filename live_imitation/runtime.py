"""Gate 3 Core #3: Cooperative MPS Live Trainer + 20 Hz Live Imitation Session Runtime.

Architecture:
  - Main thread (20 Hz): owns SO-101 hardware, dual USB cameras, Active Leader Sync,
    calibrated voice trigger, ChunkExecutor, and in-place HUD.
  - Background trainer thread (MPS fp32): ingests newly committed y=1 episodes (batch-encoding
    h=1 frames once through FrozenDINOv2Small), locks normalization permanently after N=2
    successful episodes (Decision 1.3B), trains SpatialHead + 3x512 Denoiser in blocks of 5
    Adam steps (lr=3e-4, Stanford Appendix A.2), and publishes weights atomically to inference.
  - Cooperative Metal Gate: before each 5 Hz inference query (or episode DINOv2 encoding),
    the control thread asks the trainer to pause between gradient steps and call
    `torch.mps.synchronize()` so Apple Metal's FIFO queue is 100% drained -> zero missed ticks.
"""

from __future__ import annotations

import copy
import json
import queue
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from live_imitation.buffer import CachedPatchBuffer, EpisodeArchiver, EpisodeData
from live_imitation.cameras import DualCameraRig, discover_macos_cameras
from live_imitation.model import CURVE_DIM, FrozenDINOv2Small, LivePolicy
from live_imitation.guide_window import GuideWindow
from live_imitation.placement import Layout, SpotPlan
from live_imitation.session_manifest import describe, finish_manifest, write_manifest
from live_imitation.table_objects import EMPTY_TABLE_PICTURE, EpisodeTableLog
from live_imitation.robot import (
    ChunkExecutor,
    ControlMode,
    CosineSyncRamp,
    MicVoiceTrigger,
    RawKeyboard,
    RigConfig,
    SEAM_DECAY,
    SO101Rig,
    TakeoverStateMachine,
)
from live_imitation.viewer import (
    MODE_AUTO,
    MODE_HUMAN,
    MODE_STANDBY,
    MODE_SYNCED,
    MODE_SYNCING,
    NetViewDisplay,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


# =============================================================================
# 1. COOPERATIVE MPS LIVE TRAINER CORE
# =============================================================================


class CooperativeMPSTrainer:
    """Background trainer sharing one Apple M4 Max Metal GPU safely with 5 Hz inference."""

    def __init__(
        self,
        encoder: FrozenDINOv2Small,
        buffer: CachedPatchBuffer,
        device: torch.device,
        batch_size: int = 256,
        lr: float = 3e-4,
        lock_after_episodes: int = 2,
        steps_per_publish: int = 5,
        grad_clip_norm: float = 10.0,
    ):
        self.encoder = encoder
        self.buffer = buffer
        self.device = device
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.lock_after_episodes = int(lock_after_episodes)
        self.steps_per_publish = int(steps_per_publish)
        self.grad_clip_norm = float(grad_clip_norm)

        self.train_policy = LivePolicy(grid_size=encoder.grid_size).to(device)
        self.infer_policy = copy.deepcopy(self.train_policy).to(device).eval()
        for p in self.infer_policy.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.train_policy.parameters(), lr=self.lr)

        # Cooperative Metal gate: main thread requests pause -> trainer drains Metal & yields.
        self._pause_requested = threading.Event()
        self._pause_deadline = 0.0
        self._trainer_paused = threading.Event()
        self._trainer_paused.set()  # idle before start()
        self._gpu_lock = threading.Lock()
        self._stop = threading.Event()

        self._ingest_q: queue.Queue[EpisodeData] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="mps-live-trainer", daemon=True)

        # Telemetry
        self.stats_locked = False
        self.grad_steps = 0
        self.weights_version = 0
        self.last_publish_ts = 0.0
        self.loss_ema: float | None = None
        self.non_finite_skips = 0
        self.last_encode_ms = 0.0
        self.train_step_ms_ema: float | None = None
        self._train_started_ts: float | None = None
        self.error: str | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._pause_requested.clear()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def submit_episode(self, ep: EpisodeData) -> None:
        if ep.outcome_y == 1:
            self._ingest_q.put(ep)

    def request_pause(self, max_pause_s: float = 0.15) -> None:
        """Signal trainer to finish its current ~8-13 ms step, flush Metal, and yield GPU.

        Includes a safety deadline (`max_pause_s`) so an abandoned pre-pause can never leave
        the trainer wedged even if the caller transitions out of AUTO before querying.
        """
        self._pause_deadline = time.perf_counter() + float(max_pause_s)
        self._pause_requested.set()

    def resume(self) -> None:
        self._pause_deadline = 0.0
        self._pause_requested.clear()

    @torch.inference_mode()
    def query_policy(
        self,
        pair_u8: np.ndarray,   # uint8 (2, 140, 140, 3)
        joints_f32: np.ndarray,  # float32 (6,)
    ) -> tuple[np.ndarray, float, float]:
        """Run 5 Hz inference safely on Metal, returning (chunks_8x5x6, infer_ms, policy_lag_ms)."""
        self.request_pause(max_pause_s=1.0)
        try:
            self._trainer_paused.wait(timeout=0.10)
            t0 = time.perf_counter()
            with self._gpu_lock:
                views = torch.from_numpy(pair_u8).to(self.device)  # (2, 140, 140, 3)
                patches = self.encoder.encode_views(views).unsqueeze(0)  # (1, 2, 384, 10, 10)
                q_t = torch.from_numpy(joints_f32).to(self.device).unsqueeze(0)  # (1, 6)
                chunks = self.infer_policy.predict_chunks(patches, q_t)  # (8, 5, 6)
                _sync_device(self.device)
                chunks_np = chunks.cpu().numpy()
                lag_ms = (time.perf_counter() - self.last_publish_ts) * 1000.0 if self.last_publish_ts > 0 else 0.0
            infer_ms = (time.perf_counter() - t0) * 1000.0
            return chunks_np, infer_ms, lag_ms
        finally:
            self.resume()

    def _publish_weights(self) -> None:
        """Copy latest trained weights + normalization buffers into infer_policy atomically."""
        with self._gpu_lock:
            self.infer_policy.load_state_dict(self.train_policy.state_dict(), strict=True)
            _sync_device(self.device)
            self.weights_version += 1
            self.last_publish_ts = time.perf_counter()

    def _drain_ingest_queue(self) -> None:
        while not self._ingest_q.empty():
            ep = self._ingest_q.get_nowait()
            try:
                t0 = time.perf_counter()
                with self._gpu_lock:
                    added = self.buffer.encode_and_add(ep, self.encoder)
                    _sync_device(self.device)
                self.last_encode_ms = (time.perf_counter() - t0) * 1000.0

                if (
                    added > 0
                    and not self.stats_locked
                    and self.buffer.success_episodes >= self.lock_after_episodes
                ):
                    q_all, c_all, m_all = self.buffer.get_all_states_chunks_masks()
                    with self._gpu_lock:
                        self.train_policy.lock_normalization(q_all, c_all, m_all, min_std=1e-2)
                        self.infer_policy.load_state_dict(self.train_policy.state_dict(), strict=True)
                        _sync_device(self.device)
                    self.stats_locked = True
                    self.last_publish_ts = time.perf_counter()
                    self._train_started_ts = time.perf_counter()
            finally:
                self._ingest_q.task_done()

    def _run(self) -> None:
        try:
            block_steps = 0
            while not self._stop.is_set():
                # 1. Always yield immediately when main thread requests GPU for 5 Hz inference.
                #    Auto-expire stale pre-pause if deadline passes without a query_policy().
                if self._pause_requested.is_set():
                    if time.perf_counter() > self._pause_deadline:
                        self._pause_requested.clear()
                    else:
                        self._trainer_paused.set()
                        time.sleep(0.001)
                        continue

                # 2. Ingest any newly committed y=1 episodes.
                if not self._ingest_q.empty():
                    self._trainer_paused.clear()
                    self._drain_ingest_queue()
                    self._trainer_paused.set()
                    continue

                # 3. Wait until N successful episodes have locked mean/std (Decision 1.3B).
                if not self.stats_locked or self.buffer.size == 0:
                    self._trainer_paused.set()
                    time.sleep(0.01)
                    continue

                # 4. Run 1 gradient step in fp32 (fastest on M4 Max Metal!), flush, check pause.
                self._trainer_paused.clear()
                t0 = time.perf_counter()
                with self._gpu_lock:
                    patches, states, chunks, masks = self.buffer.sample(self.batch_size)
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self.train_policy.ddpm_loss(patches, states, chunks, masks)
                    if torch.isfinite(loss):
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self.train_policy.parameters(), self.grad_clip_norm
                        )
                        if torch.isfinite(grad_norm):
                            self.optimizer.step()
                            self.grad_steps += 1
                            block_steps += 1
                            val = float(loss.item())
                            self.loss_ema = val if self.loss_ema is None else (0.95 * self.loss_ema + 0.05 * val)
                        else:
                            self.non_finite_skips += 1
                            self.optimizer.zero_grad(set_to_none=True)
                    else:
                        self.non_finite_skips += 1
                    _sync_device(self.device)

                step_ms = (time.perf_counter() - t0) * 1000.0
                self.train_step_ms_ema = (
                    step_ms if self.train_step_ms_ema is None else (0.95 * self.train_step_ms_ema + 0.05 * step_ms)
                )

                # Publish fresh weights every 5 gradient steps (Stanford Appendix A.2).
                if block_steps >= self.steps_per_publish:
                    self._publish_weights()
                    block_steps = 0

                if self._pause_requested.is_set():
                    self._trainer_paused.set()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self._trainer_paused.set()

    def save_checkpoint(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with self._gpu_lock:
            torch.save(
                {
                    "model_state_dict": self.train_policy.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "grad_steps": self.grad_steps,
                    "weights_version": self.weights_version,
                    "stats_locked": self.stats_locked,
                    "batch_size": self.batch_size,
                    "lr": self.lr,
                },
                out_dir / "policy.pt",
            )
            stats = {
                "stats_locked": self.stats_locked,
                "q_mean": self.train_policy.q_mean.detach().cpu().tolist(),
                "q_std": self.train_policy.q_std.detach().cpu().tolist(),
                "a_mean": self.train_policy.a_mean.detach().cpu().tolist(),
                "a_std": self.train_policy.a_std.detach().cpu().tolist(),
                "c_mean": self.train_policy.c_mean.detach().cpu().tolist(),
                "c_std": self.train_policy.c_std.detach().cpu().tolist(),
            }
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    @property
    def grad_steps_per_sec(self) -> float:
        if self._train_started_ts is None or self.grad_steps == 0:
            return 0.0
        elapsed = max(1e-3, time.perf_counter() - self._train_started_ts)
        return self.grad_steps / elapsed


# =============================================================================
# 2. LIVE 20 HZ SESSION RUNTIME
# =============================================================================


@dataclass
class LiveSessionConfig:
    hz: float = 20.0
    batch_size: int = 256
    lr: float = 3e-4
    lock_after_episodes: int = 2
    buffer_capacity: int = 16000
    max_step_deg: float = 15.0
    follower_accel: int = 254
    sync_speed_dps: float = 65.0
    cam_warmup_s: float = 2.0
    mic_thresh: float | None = None
    mic_device: int | str | None = None
    no_mic: bool = False
    show_view: bool = True
    layout_path: Path | None = None  # placement layout; None = no placement guide
    purpose: str = "unspecified"  # what this session is for, e.g. demos, baseline, eval (kept in the manifest)
    note: str = ""
    release_on_exit: bool = False
    front_cam_idx: int | None = None
    wrist_cam_idx: int | None = None
    sessions_root: Path = Path("./results/sessions")


def _rms_bar(rms: float, thresh: float, width: int = 10) -> str:
    scale = max(thresh * 2.0, 1e-4)
    filled = int(min(width, round((rms / scale) * width)))
    marker = int(min(width - 1, round((thresh / scale) * width)))
    chars = ["#" if i < filled else "." for i in range(width)]
    chars[marker] = "|"
    return "[" + "".join(chars) + "]"


def _pct(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    p = np.percentile(arr, [0, 50, 95, 100])
    return {k: round(float(v), 2) for k, v in zip(("min", "median", "p95", "max"), p)}


def run_live_session(cfg: LiveSessionConfig) -> dict:
    ts_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = cfg.sessions_root / ts_name
    session_dir.mkdir(parents=True, exist_ok=True)

    # What this session runs on: the commit, the layout, the table reference and every setting.
    manifest = write_manifest(
        session_dir, asdict(cfg), purpose=cfg.purpose, note=cfg.note,
        layout_path=cfg.layout_path, reference_path=EMPTY_TABLE_PICTURE,
        model={"encoder": "DINOv2 ViT-S/14, frozen", "picture_px": 140, "plan_numbers": CURVE_DIM,
               "candidates": 8, "seam_decay": SEAM_DECAY.tolist()},
    )
    print(describe(manifest))
    if manifest["git"].get("uncommitted"):
        print("[WARN] Code has uncommitted changes; the difference is saved in uncommitted.diff")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== SO-101 LIVE IMITATION SESSION ({ts_name}) ===")
    print(f"Device: {device} | batch_size={cfg.batch_size} | N_lock={cfg.lock_after_episodes} | lr={cfg.lr}")

    # 1. Open & warm up dual USB cameras (2.0s lets C920 macOS autofocus settle cleanly).
    names, f_idx, w_idx = discover_macos_cameras()
    if cfg.front_cam_idx is not None:
        f_idx = cfg.front_cam_idx
    if cfg.wrist_cam_idx is not None:
        w_idx = cfg.wrist_cam_idx
    if f_idx is None or w_idx is None:
        raise RuntimeError(f"Could not auto-detect both USB cameras (found: {names})")
    print(f"Opening cameras: front=[{f_idx}] {names[f_idx]}, wrist=[{w_idx}] {names[w_idx]}...")
    cams = DualCameraRig(f_idx, w_idx, size=140)
    cams.start()
    if cfg.cam_warmup_s > 0:
        print(f"Warming up camera autofocus ({cfg.cam_warmup_s:.1f}s)...")
        time.sleep(cfg.cam_warmup_s)

    viewer: NetViewDisplay | None = None
    if cfg.show_view:
        viewer = NetViewDisplay(tile_px=420)
        viewer.start()
        init_pair, _ = cams.get_pair()
        viewer.publish(init_pair, MODE_STANDBY, "Loading model & calibrating mic...")

    # Placement guide: a second window showing where the object goes next (its own process, like the viewer).
    spot_plan: SpotPlan | None = None
    guide_win: GuideWindow | None = None
    if cfg.layout_path is not None and EMPTY_TABLE_PICTURE.exists():
        spot_plan = SpotPlan(Layout.load(cfg.layout_path))
        guide_win = GuideWindow(cfg.layout_path, EMPTY_TABLE_PICTURE)
        guide_win.start()
    elif cfg.layout_path is not None:
        print("Placement guide off: no empty-table picture (run: python scripts/table_check.py --set-empty)")

    # 2. Load FrozenDINOv2Small + pre-allocated fp16 replay slab + cooperative trainer.
    print("Loading FrozenDINOv2Small (pretrained) + pre-allocating fp16 patch buffer...")
    encoder = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(device).eval()
    buffer = CachedPatchBuffer(capacity=cfg.buffer_capacity, grid_size=10, device=device)
    trainer = CooperativeMPSTrainer(
        encoder=encoder,
        buffer=buffer,
        device=device,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        lock_after_episodes=cfg.lock_after_episodes,
    )
    archiver = EpisodeArchiver(session_dir)

    # Warm up Metal shaders with 1 dummy inference pass before enabling robot torque.
    dummy_pair, _ = cams.get_pair()
    trainer.query_policy(dummy_pair, np.zeros(6, dtype=np.float32))
    print("Metal shaders warmed up.")

    # 3. Connect SO-101 leader & follower + calibrate MacBook mic.
    rig = SO101Rig(RigConfig(max_step_deg=cfg.max_step_deg, follower_accel=cfg.follower_accel))
    sm = TakeoverStateMachine(sync_speed_dps=cfg.sync_speed_dps)
    executor = ChunkExecutor(max_step=cfg.max_step_deg, control_hz=cfg.hz)
    mic = MicVoiceTrigger(
        threshold=cfg.mic_thresh if cfg.mic_thresh is not None else 0.025,
        device=cfg.mic_device,
    )

    print("Connecting to SO-101 leader & follower...")
    rig.connect()

    mic_cal_stats: dict | None = None
    if not cfg.no_mic:
        if mic.start():
            if cfg.mic_thresh is None:
                mic_cal_stats = mic.calibrate()
            else:
                print(f"Mic voice trigger active ({mic.device_name}, threshold={mic.threshold:.4f})")
        else:
            print(f"[WARN] Mic unavailable ({mic.error}) — Spacebar controls still active.")

    print("Seeding follower Goal_Position <- Present_Position (raw ticks) and enabling torque...")
    q0 = rig.enable_follower_safe()
    executor.reset(q0)
    home_q = q0.copy()

    trainer.start()
    archiver.start()

    print(
        "\n=== CONTROLS (work in BOTH Full-Screen Camera Window AND Terminal!) ===\n"
        "  STANDBY (not recording — trainer keeps learning while you reset object!):\n"
        "    SPACE      : sync leader & position arm manually (say 'GO' -> move -> 'DONE')\n"
        "    h          : save current pose as Home   | g : glide follower smoothly to Home\n"
        "    n / ENTER  : start next episode\n"
        "  DURING EPISODE:\n"
        "    SPACE      : pause follower & sync leader -> say 'GO' (or SPACE) for 1:1 HUMAN [h=1]\n"
        "    VOICE/SPC  : exit HUMAN [h=1] back to AUTO [h=0] (c = cancel sync)\n"
        "    w          : mark SUCCESS (y=1) immediately (even from HUMAN!) -> STANDBY\n"
        "    f          : mark FAIL    (y=0) & archive only                -> STANDBY\n"
        "  q / Ctrl-C   : save checkpoint & safe shutdown (leader limp, follower holding)\n"
    )

    dt_target = 1.0 / cfg.hz
    in_episode = False
    episode_id = 0
    going_home_ramp: CosineSyncRamp | None = None
    going_home_t0 = 0.0

    # Active episode recording lists
    ep_imgs: list[np.ndarray] = []
    ep_q: list[np.ndarray] = []
    ep_a: list[np.ndarray] = []
    ep_h: list[int] = []
    ep_ts: list[float] = []
    ep_loads: list[np.ndarray] = []
    ep_currents: list[np.ndarray] = []
    ep_plans: list[tuple[int, np.ndarray, int]] = []  # (tick row, raw (8,5,6) candidates, chosen index)

    # Telemetry
    episodes_meta: list[dict] = []
    loop_work_ms: list[float] = []
    infer_latencies_ms: list[float] = []
    policy_lags_ms: list[float] = []
    cam_ages_ms: list[float] = []
    max_step_seen = 0.0
    tick_idx = 0
    session_t0 = time.perf_counter()
    last_train_log_ts = 0.0

    def log_event(msg: str) -> None:
        elapsed = time.perf_counter() - session_t0
        print(f"[{elapsed:6.1f}s] {msg}", flush=True)

    table_log = EpisodeTableLog(session_dir, log_event)  # where each object is when an episode starts

    log_event("STANDBY — position arm (SPACE -> 'go' -> 'h' to save Home), or press 'n' to start Ep 1")

    def enter_human_now(fq: np.ndarray) -> None:
        trainer.resume()
        rig.disable_leader_torque()
        sm.enter_human()
        if mic.enabled:
            mic.arm(debounce_s=0.70)
        tag = f"Ep {episode_id} HUMAN [h=1] recording" if in_episode else "STANDBY manual move (not recording)"
        log_event(tag)

    def return_to_auto_now(fq: np.ndarray, msg: str = "AUTO [h=0] resumed") -> None:
        trainer.resume()
        rig.disable_leader_torque()
        sm.exit_to_auto()
        mic.disarm()
        # Preserve executor.last_cmd so bootstrap tick keeps exact gravity-comp Goal_Position!
        executor.clear_chunk()
        log_event(msg)

    def commit_episode(outcome_y: int) -> None:
        nonlocal in_episode, ep_imgs, ep_q, ep_a, ep_h, ep_ts, ep_loads, ep_currents, ep_plans
        trainer.resume()
        rig.disable_leader_torque()
        sm.exit_to_auto()
        mic.disarm()
        in_episode = False

        t_len = len(ep_q)
        h1_cnt = int(sum(ep_h))
        if t_len > 0:
            q_arr = np.stack(ep_q, axis=0)
            a_arr = np.stack(ep_a, axis=0)
            load_arr = np.stack(ep_loads, axis=0)
            curr_arr = np.stack(ep_currents, axis=0)
            ep = EpisodeData(
                episode_id=episode_id,
                images=np.stack(ep_imgs, axis=0),
                states=q_arr,
                actions=a_arr,
                human=np.asarray(ep_h, dtype=np.uint8),
                outcome_y=outcome_y,
                timestamps=np.asarray(ep_ts, dtype=np.float64),
                loads_pct=load_arr,
                currents_ma=curr_arr,
                plan_ticks=np.asarray([p[0] for p in ep_plans], dtype=np.int32),
                plan_chunks=(
                    np.stack([p[1] for p in ep_plans], axis=0).astype(np.float32)
                    if ep_plans
                    else np.zeros((0, 8, 5, 6), dtype=np.float32)
                ),
                plan_choice=np.asarray([p[2] for p in ep_plans], dtype=np.int8),
            )
            archiver.submit(ep)
            if outcome_y == 1:
                trainer.submit_episode(ep)
            arm_track_max = float(np.max(np.abs(a_arr[:, :5] - q_arr[:, :5])))
            arm_load_max = float(np.nanmax(np.abs(load_arr[:, :5]))) if np.isfinite(load_arr[:, :5]).any() else 0.0
            arm_curr_max = float(np.nanmax(curr_arr[:, :5])) if np.isfinite(curr_arr[:, :5]).any() else 0.0
            episodes_meta.append(
                {
                    "episode_id": episode_id,
                    "outcome_y": outcome_y,
                    "steps": t_len,
                    "h1_steps": h1_cnt,
                    "h1_fraction": round(h1_cnt / max(1, t_len), 3),
                    "grad_steps_at_end": trainer.grad_steps,
                    "buffer_frames": buffer.size,
                    "arm_max_track_err_deg": round(arm_track_max, 2),
                    "arm_max_load_pct": round(arm_load_max, 1),
                    "arm_max_current_ma": round(arm_curr_max, 1),
                }
            )
            tag = "SUCCESS y=1 -> learner" if outcome_y == 1 else "FAIL y=0 -> archived"
            log_event(
                f"Ep {episode_id} SAVED ({tag}, h1={h1_cnt}/{t_len}, max_load={arm_load_max:.0f}%, "
                f"max_curr={arm_curr_max:.0f}mA, max_err={arm_track_max:.1f}°) — 'g'=Home, 'n'=next"
            )
        else:
            log_event(f"Ep {episode_id} empty — press 'n' to start")
        if spot_plan is not None:
            log_event(f"Next spot: {spot_plan.episode_done().name} ('[' / ']' to pick another)")

        ep_imgs, ep_q, ep_a, ep_h, ep_ts, ep_loads, ep_currents, ep_plans = [], [], [], [], [], [], [], []

    try:
        with RawKeyboard() as kb:
            next_tick = time.perf_counter()
            while True:
                t_start = time.perf_counter()
                follower_q = rig.read_follower()
                leader_q = rig.read_leader()
                pair_u8, cam_meta = cams.get_pair()
                cam_ages_ms.append(float(cam_meta["max_age_ms"]))

                # 1. Keyboard handling (merged from BOTH Terminal AND Full-Screen Camera Window!)
                keys = kb.poll_keys()
                if viewer is not None:
                    keys.extend(viewer.poll_keys())
                if guide_win is not None:
                    keys.extend(guide_win.poll_keys())

                stop_now = False
                for ch in keys:
                    if ch in ("q", "Q"):
                        if in_episode:
                            commit_episode(outcome_y=0)
                        stop_now = True
                    elif ch == " ":
                        going_home_ramp = None
                        if sm.mode == ControlMode.AUTO:
                            trainer.resume()
                            rig.enable_leader_sync_safe()
                            sm.request_sync(
                                follower_q,
                                leader_q,
                                now=t_start,
                                hold_cmd_q=executor.last_cmd,
                            )
                            if sm.sync_ready and mic.enabled:
                                mic.arm(debounce_s=0.40)
                            log_event("SYNCING leader to follower...")
                        elif sm.mode == ControlMode.SYNCING:
                            enter_human_now(follower_q)
                        elif sm.mode == ControlMode.HUMAN:
                            return_to_auto_now(
                                follower_q,
                                msg="AUTO [h=0] resumed" if in_episode else "STANDBY holding pose",
                            )
                    elif ch in ("c", "C") and sm.mode == ControlMode.SYNCING:
                        return_to_auto_now(
                            follower_q,
                            msg="Sync cancelled -> AUTO" if in_episode else "Sync cancelled -> STANDBY",
                        )
                    elif not in_episode:
                        if ch in ("n", "N", "\n", "\r"):
                            going_home_ramp = None
                            rig.disable_leader_torque()
                            mic.disarm()
                            episode_id += 1
                            in_episode = True
                            planned = (
                                {"name": spot_plan.spot.name, "role": spot_plan.spot.role, "centre_mm": list(spot_plan.spot.centre_mm)}
                                if spot_plan is not None
                                else None
                            )
                            table_log.record(episode_id, cams.front.latest().raw_bgr, planned)  # measured on a background thread
                            if guide_win is not None:
                                guide_win.pause()
                            ep_imgs, ep_q, ep_a, ep_h, ep_ts, ep_loads, ep_currents, ep_plans = [], [], [], [], [], [], [], []
                            sm.exit_to_auto()
                            executor.clear_chunk()
                            log_event(
                                f"Ep {episode_id} START (LIVE AUTO POLICY)"
                                if trainer.stats_locked
                                else f"Ep {episode_id} START (demo {buffer.success_episodes + 1}/{cfg.lock_after_episodes}: SPACE to steer)"
                            )
                        elif ch in ("[", "]") and spot_plan is not None:
                            log_event(f"Next spot: {spot_plan.step(+1 if ch == ']' else -1).name}")
                        elif ch in ("h", "H"):
                            home_q = follower_q.copy()
                            log_event("Saved current follower pose as Home (press 'g' in STANDBY to return)")
                        elif ch in ("g", "G"):
                            rig.disable_leader_torque()
                            sm.exit_to_auto()
                            mic.disarm()
                            going_home_ramp = CosineSyncRamp(follower_q, home_q, speed_dps=50.0)
                            going_home_t0 = t_start
                            log_event("Gliding follower smoothly to Home pose...")
                    else:
                        if ch in ("w", "W"):
                            commit_episode(outcome_y=1)
                        elif ch in ("f", "F"):
                            commit_episode(outcome_y=0)

                if stop_now:
                    break

                # 2. Voice trigger handling (works in BOTH Episode and STANDBY positioning!)
                if mic.enabled and mic.consume_trigger():
                    if sm.mode == ControlMode.SYNCING and sm.sync_ready:
                        enter_human_now(follower_q)
                    elif sm.mode == ControlMode.HUMAN:
                        return_to_auto_now(
                            follower_q,
                            msg="Voice -> AUTO [h=0]" if in_episode else "Voice -> STANDBY holding",
                        )

                # 3. Control step
                if not in_episode:
                    if sm.mode == ControlMode.SYNCING:
                        leader_wp, became_ready = sm.step_sync(leader_q, now=t_start)
                        rig.send_leader(leader_wp, leader_q)
                        if became_ready and mic.enabled:
                            mic.arm(debounce_s=0.35)
                            log_event("SYNCED! Grab leader -> say 'GO' (or SPACE)")
                        rig.send_follower(sm.hold_follower_q, follower_q)
                    elif sm.mode == ControlMode.HUMAN:
                        cmd_q = rig.send_follower(leader_q, follower_q)
                        executor.record_commanded(cmd_q)
                    elif going_home_ramp is not None:
                        elapsed = t_start - going_home_t0
                        wp = going_home_ramp.waypoint(elapsed)
                        cmd_q = rig.send_follower(wp, follower_q)
                        executor.record_commanded(cmd_q)
                        if going_home_ramp.is_ramp_done(elapsed):
                            going_home_ramp = None
                            log_event("At Home pose — reset object and press 'n' (or Enter)")
                else:
                    if sm.mode == ControlMode.SYNCING:
                        leader_wp, became_ready = sm.step_sync(leader_q, now=t_start)
                        rig.send_leader(leader_wp, leader_q)
                        if became_ready and mic.enabled:
                            mic.arm(debounce_s=0.35)
                            log_event("SYNCED! Grab leader -> say 'GO' (or SPACE)")
                        cmd_q = rig.send_follower(sm.hold_follower_q, follower_q)
                        executor.record_commanded(cmd_q)
                        h_flag = 0
                    elif sm.mode == ControlMode.HUMAN:
                        cmd_q = rig.send_follower(leader_q, follower_q)
                        executor.record_commanded(cmd_q)
                        h_flag = 1
                    else:
                        if trainer.stats_locked:
                            # 1. Always write this tick's motor command FIRST (zero inference latency):
                            #    on bootstrap (0 remaining), hold `executor.last_cmd` (preserves gravity-comp
                            #    Goal_Position -> 0.0 deg handback jolt!) while prefetching [slot 1..4].
                            if executor.steps_remaining() == 0:
                                hold_q = executor.last_cmd if executor.last_cmd is not None else follower_q
                                cmd_q = rig.send_follower(hold_q, follower_q)
                            else:
                                raw_target = executor.next_target()
                                cmd_q = rig.send_follower(raw_target, follower_q)
                            executor.record_commanded(cmd_q)

                            # 2. 1-tick early prefetch (Stanford Appendix A.1):
                            #    - 1 step left -> pre-pause trainer 50 ms ahead so Metal drains cleanly.
                            #    - 0 steps left -> we just sent tick t's command; hide ~10 ms inference
                            #      inside tick t's remaining ~47 ms, skip slot 0 (tick t), and load
                            #      raw [slot 1..4] anchored at cmd_q for ticks t+1..t+4!
                            if executor.steps_remaining() == 1:
                                trainer.request_pause()
                            elif executor.steps_remaining() == 0:
                                chunks_856, inf_ms, lag_ms = trainer.query_policy(pair_u8, follower_q)
                                infer_latencies_ms.append(inf_ms)
                                policy_lags_ms.append(lag_ms)
                                executor.select_and_load(chunks_856, anchor=cmd_q)
                                # Log the raw plan: this tick's row index is len(ep_q) (appended below).
                                ep_plans.append((len(ep_q), chunks_856, executor.last_choice))
                        else:
                            # Holding still safely while waiting for initial N=2 demos
                            hold_q = executor.last_cmd if executor.last_cmd is not None else follower_q
                            cmd_q = rig.send_follower(hold_q, follower_q)
                            executor.record_commanded(cmd_q)
                        h_flag = 0

                    step_jump = float(np.max(np.abs(cmd_q - follower_q)))
                    if step_jump > max_step_seen:
                        max_step_seen = step_jump

                    # Passive STS3215 effort telemetry (Present_Load % + Present_Current mA, ~1 ms)
                    loads_pct, currents_ma = rig.read_follower_effort()

                    ep_imgs.append(pair_u8)
                    ep_q.append(follower_q)
                    ep_a.append(cmd_q)
                    ep_h.append(h_flag)
                    ep_ts.append(t_start)
                    ep_loads.append(loads_pct)
                    ep_currents.append(currents_ma)

                t_work_ms = (time.perf_counter() - t_start) * 1000.0
                loop_work_ms.append(t_work_ms)
                tick_idx += 1

                # 4. Publish exact 140x140 network crops + 2-line HUD to Full-Screen Camera Window (~0.003 ms)
                loss_s = f"{trainer.loss_ema:.3f}" if trainer.loss_ema is not None else "n/a"
                inf_s = f"{infer_latencies_ms[-1]:.1f}ms" if infer_latencies_ms else "n/a"
                mic_s = f"{mic.last_rms:.3f}/{mic.threshold:.3f}" if mic.enabled else "off"
                telemetry = (
                    f"TRAIN: {trainer.grad_steps} ({trainer.grad_steps_per_sec:.0f}/s) loss={loss_s} v={trainer.weights_version} "
                    f"| D_H={buffer.size} (y1={buffer.success_episodes}) | MIC={mic_s} | dt={t_work_ms:.1f}ms inf={inf_s}"
                )

                if viewer is not None:
                    if not in_episode:
                        if sm.mode == ControlMode.SYNCING:
                            v_mode = MODE_SYNCED if sm.sync_ready else MODE_SYNCING
                            v_banner = (
                                "STANDBY SYNCED! Grab leader -> say 'GO' (or SPACE) to position"
                                if sm.sync_ready
                                else "STANDBY SYNCING leader to follower..."
                            )
                        elif sm.mode == ControlMode.HUMAN:
                            v_mode = MODE_HUMAN
                            v_banner = "STANDBY MANUAL MOVE (not recording) | 'h'=save Home  'DONE'/SPACE=hold"
                        else:
                            v_mode = MODE_STANDBY
                            v_banner = f"STANDBY (after Ep {episode_id}) | 'n'=start Ep {episode_id + 1}  'g'=Home  'h'=set Home  SPACE=move"
                    elif sm.mode == ControlMode.SYNCING:
                        v_mode = MODE_SYNCED if sm.sync_ready else MODE_SYNCING
                        v_banner = (
                            f"Ep {episode_id} SYNCED! Grab leader -> say 'GO' (or SPACE)"
                            if sm.sync_ready
                            else f"Ep {episode_id} SYNCING leader to follower..."
                        )
                    elif sm.mode == ControlMode.HUMAN:
                        v_mode = MODE_HUMAN
                        v_banner = f"Ep {episode_id} HUMAN [h=1] RECORDING (t={len(ep_q)}) | 'w'=SUCCESS  'f'=FAIL  'DONE'=AUTO"
                    else:
                        v_mode = MODE_AUTO
                        if trainer.stats_locked:
                            v_banner = f"Ep {episode_id} AUTO [LIVE POLICY] (t={len(ep_q)}) | SPACE=takeover  'w'=SUCCESS  'f'=FAIL"
                        else:
                            v_banner = f"Ep {episode_id} AUTO [HOLD demo {buffer.success_episodes}/{cfg.lock_after_episodes}] | SPACE=steer  'w'=SUCCESS"
                    viewer.publish(pair_u8, v_mode, v_banner, telemetry)
                if guide_win is not None and not in_episode:
                    guide_win.show(cams.front.latest().raw_bgr, spot_plan.number)

                # Periodic 5s heartbeat in Terminal ONLY while actively training (never spams!)
                if trainer.stats_locked and (t_start - last_train_log_ts) >= 5.0:
                    last_train_log_ts = t_start
                    log_event(telemetry)

                # 5. Fixed-rate 20 Hz sleep
                next_tick += dt_target
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

    except KeyboardInterrupt:
        if in_episode:
            commit_episode(outcome_y=0)
    finally:
        mic.stop()
        trainer.stop()
        trainer.save_checkpoint(session_dir)
        archiver.close()
        table_log.close()
        if guide_win is not None:
            guide_win.close()
        if viewer is not None:
            viewer.close()
        cams.close()
        arm_state = rig.shutdown(release_torque=cfg.release_on_exit)
        print(f"\nShutdown complete: leader=torque-off, follower={arm_state}")

    summary = {
        "session_dir": str(session_dir),
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "lock_after_episodes": cfg.lock_after_episodes,
        "stats_locked": trainer.stats_locked,
        "grad_steps": trainer.grad_steps,
        "grad_steps_per_sec": round(trainer.grad_steps_per_sec, 2),
        "train_step_ms_ema": round(trainer.train_step_ms_ema, 2) if trainer.train_step_ms_ema else None,
        "weights_version": trainer.weights_version,
        "final_loss_ema": round(trainer.loss_ema, 5) if trainer.loss_ema is not None else None,
        "non_finite_skips": trainer.non_finite_skips,
        "trainer_error": trainer.error,
        "buffer_frames_D_H": buffer.size,
        "success_episodes": buffer.success_episodes,
        "archived_episodes": archiver.saved_count,
        "archiver_errors": archiver.errors,
        "mic_calibration": mic_cal_stats,
        "loop_work_ms": {**_pct(loop_work_ms), "misses_ge_50ms": int(sum(x >= 50.0 for x in loop_work_ms))},
        "inference_ms": {**_pct(infer_latencies_ms), "queries": len(infer_latencies_ms)},
        "policy_lag_ms": _pct(policy_lags_ms),
        "camera_max_age_ms": _pct(cam_ages_ms),
        "max_step_cmd_deg": round(max_step_seen, 3),
        "arm_shutdown_state": arm_state,
        "episodes": episodes_meta,
    }
    out_path = session_dir / "session_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    finish_manifest(session_dir, episodes=len(episodes_meta),
                    successes=sum(e["outcome_y"] for e in episodes_meta), grad_steps=trainer.grad_steps)
    print("\n=== LIVE IMITATION SESSION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved checkpoint & summary to {session_dir}")
    return summary
