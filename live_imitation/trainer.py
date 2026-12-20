"""The background trainer that shares one Apple Metal GPU with the 20 Hz control loop.

A background thread (MPS fp32) ingests newly committed y=1 episodes (batch-encoding h=1 frames once
through FrozenDINOv2Small), locks normalization permanently after N=2 successful episodes (Decision 1.3B),
trains SpatialHead + 3x512 Denoiser in blocks of 5 Adam steps (lr=3e-4, Stanford Appendix A.2), and
publishes weights atomically to inference.

Cooperative Metal Gate: before each 5 Hz inference query (or episode DINOv2 encoding), the control thread
asks the trainer to pause between gradient steps and call `torch.mps.synchronize()` so Apple Metal's FIFO
queue is 100% drained -> zero missed ticks.

Moved unchanged out of runtime.py (which still imports it from here).
"""

from __future__ import annotations

import copy
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from live_imitation.buffer import CachedPatchBuffer, EpisodeData
from live_imitation.model import FrozenDINOv2Small, LivePolicy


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
        head_lr_scale: float = 1.0,
        lock_after_episodes: int = 2,
        steps_per_publish: int = 5,
        grad_clip_norm: float = 10.0,
    ):
        self.encoder = encoder
        self.buffer = buffer
        self.device = device
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.head_lr_scale = float(head_lr_scale)
        self.lock_after_episodes = int(lock_after_episodes)
        self.steps_per_publish = int(steps_per_publish)
        self.grad_clip_norm = float(grad_clip_norm)

        self.train_policy = LivePolicy(grid_size=encoder.grid_size).to(device)
        self.infer_policy = copy.deepcopy(self.train_policy).to(device).eval()
        for p in self.infer_policy.parameters():
            p.requires_grad_(False)

        # Two groups so the head can learn at its own rate: head_lr_scale 1.0 is the same as one group.
        # (Offline, 2026-12-19: the head loses the cube's position as it trains; at 0.1 it keeps most of it.)
        head = list(self.train_policy.spatial_head.parameters())
        planner = list(self.train_policy.denoiser.parameters())
        assert len(head) + len(planner) == len(list(self.train_policy.parameters())), "a trainable part is in neither group"
        self.optimizer = torch.optim.Adam(
            [{"params": head, "lr": self.lr * self.head_lr_scale}, {"params": planner, "lr": self.lr}]
        )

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

    def load_checkpoint(self, session_dir: Path) -> None:
        """Start from a saved session's network (policy.pt). Fails loudly if the architecture differs."""
        ckpt = torch.load(Path(session_dir) / "policy.pt", map_location=self.device)
        with self._gpu_lock:
            self.train_policy.load_state_dict(ckpt["model_state_dict"], strict=True)
            saved_opt = ckpt["optimizer_state_dict"]
            if len(saved_opt["param_groups"]) == len(self.optimizer.param_groups):
                self.optimizer.load_state_dict(saved_opt)
            else:   # saved before the head had its own group: the network loads, the optimizer starts fresh
                print("Note: the saved optimizer has a different layout and was not loaded (only matters for further training).")
            self.grad_steps = int(ckpt["grad_steps"])
            self.stats_locked = bool(ckpt["stats_locked"])
        self._publish_weights()

    def submit_episode(self, ep: EpisodeData) -> None:
        """Hand an episode to the learner. The buffer's rule decides which of its ticks are used, if any."""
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
                    "head_lr_scale": self.head_lr_scale,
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
