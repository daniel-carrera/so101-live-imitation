"""The Mac's side of cloud training: plan locally, send episodes up, bring new weights down.

CloudTrainer has the same methods and counters the live loop uses on CooperativeMPSTrainer (query_policy,
submit_episode, request_pause, resume, start, stop, save_checkpoint, load_checkpoint, stats_locked, grad_steps, ...),
so the loop itself does not change.

Where the learner is comes from ONE setting, the environment variable LI_CLOUD ("host:port"; with the SSH tunnel
that is always 127.0.0.1:8299), plus the shared secret LI_CLOUD_TOKEN. Neither is stored in the repository.

If the connection drops, planning carries on with the weights already here; uploads and weight requests retry
in the background, and an episode is re-sent until the learner confirms it (the learner ignores repeats).
"""
from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from pathlib import Path

import numpy as np
import torch

from live_imitation.buffer import EpisodeData, training_ticks
from live_imitation.cloud import wire
from live_imitation.resnet_policy import ResNetPolicy


def cloud_address(value: str | None = None) -> tuple[str, int] | None:
    """'host:port' from the argument or LI_CLOUD; None when neither is set."""
    value = value or os.environ.get("LI_CLOUD")
    if not value:
        return None
    host, _, port = value.rpartition(":")
    return (host or "127.0.0.1", int(port))


class Link:
    """One connection to the learner that reconnects on its own. Used by one thread at a time."""

    def __init__(self, address: tuple[str, int], token: str, timeout_s: float = 20.0):
        self.address, self.token, self.timeout_s = address, token, timeout_s
        self.sock: socket.socket | None = None
        self.bytes_up = self.bytes_down = self.reopened = 0

    def _connect(self) -> None:
        sock = socket.create_connection(self.address, timeout=self.timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            wire.send(sock, {"op": "hello", "token": self.token})
            head, _, _ = wire.recv(sock)
        except ConnectionError as exc:
            sock.close()
            raise ConnectionError(f"the learner refused the connection (wrong token?): {exc}") from exc
        if not head.get("ok"):
            sock.close()
            raise ConnectionError("the learner refused the connection")
        self.sock = sock

    def call(self, header: dict, arrays: dict | None = None, compress: tuple[str, ...] = ()) -> tuple[dict, dict]:
        """One request and its reply. A connection that had gone stale is reopened once; after that it raises
        ConnectionError (and drops the connection)."""
        for attempt in (0, 1):
            reused = self.sock is not None
            try:
                if self.sock is None:
                    self._connect()
                self.bytes_up += wire.send(self.sock, header, arrays, compress)
                head, out, n = wire.recv(self.sock)
                self.bytes_down += n
                return head, out
            except (OSError, ValueError) as exc:
                self.close()
                if attempt == 0 and reused:
                    self.reopened += 1
                    continue
                raise ConnectionError(str(exc) or type(exc).__name__) from exc

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


class _BufferView:
    """The two buffer counters the live loop shows, as last reported by the learner."""
    size = 0
    success_episodes = 0


class CloudTrainer:
    def __init__(self, device: torch.device, address: tuple[str, int] | None = None, token: str | None = None,
                 arch: str = "resnet34", learn_rule: str = "human_success", session: str = "session",
                 poll_s: float = 0.5, compress_frames: bool = True):
        self.device, self.arch, self.learn_rule, self.session = device, arch, learn_rule, session
        self.address = address
        self.token = token if token is not None else os.environ.get("LI_CLOUD_TOKEN", "")
        self.poll_s, self.compress_frames = float(poll_s), bool(compress_frames)
        if address is not None and not self.token:
            raise ValueError("LI_CLOUD_TOKEN is not set: the learner will not accept the connection")

        # Two copies: plans run on `infer_policy` while new weights are written into `_standby`, then they swap.
        self.infer_policy = ResNetPolicy(arch).to(device).eval()
        self._standby = ResNetPolicy(arch).to(device).eval()
        for p in list(self.infer_policy.parameters()) + list(self._standby.parameters()):
            p.requires_grad_(False)
        self.buffer_view = _BufferView()
        self._up_link = Link(address, self.token) if address else None      # episodes up
        self._down_link = Link(address, self.token) if address else None    # weights down

        self._uploads: queue.Queue[dict] = queue.Queue()
        self._stop = threading.Event()
        self._idle = threading.Event()      # set while no plan is being computed
        self._idle.set()
        self._threads: list[threading.Thread] = []

        # Counters the live loop and the session summary read
        self.stats_locked = False
        self.grad_steps = 0
        self.grad_steps_per_sec = 0.0
        self.weights_version = -1
        self.loss_ema: float | None = None
        self.train_step_ms_ema: float | None = None
        self.non_finite_skips = 0
        self.error: str | None = None
        self.last_encode_ms = 0.0
        # Connection counters
        self.link_ok = False
        self.weights_taken_ts = 0.0          # when the weights now in use were copied out of the learner (our clock)
        self.last_fetch_s = 0.0
        self.last_fetch_mb = 0.0
        self.last_install_ms = 0.0
        self.fetch_failures = 0
        self.last_link_error: str | None = None
        self.upload_failures = 0
        self.episodes_confirmed = 0
        self.last_upload_s = 0.0
        self.last_upload_mb = 0.0

    # ---- the same surface as CooperativeMPSTrainer
    def start(self) -> None:
        if self.address is None:
            return
        for name, fn in (("cloud-upload", self._upload_loop), ("cloud-weights", self._weights_loop)):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5.0)

    def request_pause(self, max_pause_s: float = 0.15) -> None:   # nothing trains on this chip
        pass

    def resume(self) -> None:
        pass

    def submit_episode(self, ep: EpisodeData) -> None:
        """Queue the ticks to learn from. Only their frames are sent; joints and commands are sent for every tick."""
        learn = training_ticks(ep.human, ep.keep, ep.outcome_y, self.learn_rule, ep.learn)
        if not learn.any():
            return
        self._uploads.put({
            "header": {"op": "episode", "session": self.session, "episode_id": int(ep.episode_id), "outcome_y": int(ep.outcome_y)},
            "arrays": {"states": ep.states.astype(np.float32), "actions": ep.actions.astype(np.float32),
                       "learn": learn.astype(np.uint8), "images": ep.images[learn.astype(bool)]},
        })

    @property
    def pending_uploads(self) -> int:
        return self._uploads.unfinished_tasks

    @property
    def weights_age_s(self) -> float:
        return (time.perf_counter() - self.weights_taken_ts) if self.weights_taken_ts else float("inf")

    @torch.inference_mode()
    def query_policy(self, pair_u8: np.ndarray, joints_f32: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Plan on this machine: (chunks 8x5x6, milliseconds, age of the weights in milliseconds)."""
        self._idle.clear()
        try:
            t0 = time.perf_counter()
            policy = self.infer_policy
            frames = torch.from_numpy(pair_u8).to(self.device).unsqueeze(0)
            q = torch.from_numpy(joints_f32).to(self.device).unsqueeze(0)
            chunks = policy.predict_chunks(frames, q).cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            lag_ms = self.weights_age_s * 1000.0 if self.weights_taken_ts else 0.0
            return chunks, infer_ms, lag_ms
        finally:
            self._idle.set()

    def load_checkpoint(self, session_dir: Path) -> None:
        ckpt = torch.load(Path(session_dir) / "policy.pt", map_location=self.device, weights_only=True)
        if ckpt.get("arch") != self.arch:
            raise ValueError(f"{session_dir} holds a {ckpt.get('arch', 'DINOv2')!r} network, not {self.arch!r}")
        self.infer_policy.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.grad_steps = int(ckpt["grad_steps"])
        self.stats_locked = bool(ckpt["stats_locked"])

    def save_checkpoint(self, out_dir: Path) -> None:
        """Save the weights this machine is planning with. The learner keeps its own copy (asked to save, if reachable)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": self.infer_policy.state_dict(), "arch": self.arch, "grad_steps": self.grad_steps,
                    "weights_version": self.weights_version, "stats_locked": self.stats_locked}, out_dir / "policy.pt")
        pol = self.infer_policy
        stats = {"stats_locked": self.stats_locked, **{k: getattr(pol, k).cpu().tolist() for k in ("q_mean", "q_std", "a_mean", "a_std", "c_mean", "c_std")}}
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        if self.address is not None:
            try:
                Link(self.address, self.token, timeout_s=5.0).call({"op": "save"})
            except ConnectionError:
                pass

    # ---- background threads
    def _note(self, state: dict) -> None:
        self.grad_steps = int(state["grad_steps"])
        self.grad_steps_per_sec = float(state["steps_per_sec"])
        self.loss_ema = state["loss_ema"]
        self.train_step_ms_ema = state["step_ms"]
        self.non_finite_skips = int(state["non_finite_skips"])
        self.error = state["error"]
        self.buffer_view.size = int(state["frames"])
        self.buffer_view.success_episodes = int(state["success_episodes"])
        if state["arch"] != self.arch:
            self.error = f"the learner trains a {state['arch']!r} network, this side plans with {self.arch!r}"

    def _upload_loop(self) -> None:
        link, wait = self._up_link, 0.5
        while not self._stop.is_set():
            try:
                item = self._uploads.get(timeout=0.2)
            except queue.Empty:
                continue
            while not self._stop.is_set():        # the same episode, until the learner confirms it
                try:
                    t0, before = time.perf_counter(), link.bytes_up
                    head, _ = link.call(item["header"], item["arrays"], compress=("images",) if self.compress_frames else ())
                    self.last_upload_s = time.perf_counter() - t0
                    self.last_upload_mb = (link.bytes_up - before) / 1e6
                    self._note(head["state"])
                    self.episodes_confirmed += 1
                    wait = 0.5
                    break
                except ConnectionError as exc:
                    self.last_link_error = f"upload: {exc}"
                    self.upload_failures += 1
                    self._stop.wait(wait)
                    wait = min(wait * 2.0, 5.0)
            self._uploads.task_done()
        link.close()

    def _weights_loop(self) -> None:
        link, wait = self._down_link, self.poll_s
        while not self._stop.is_set():
            try:
                asked, before = time.perf_counter(), link.bytes_down
                head, tensors = link.call({"op": "weights", "have": self.weights_version})
                self.link_ok = True
                self._note(head["state"])
                if head.get("fresh"):
                    self.last_fetch_s = time.perf_counter() - asked
                    self.last_fetch_mb = (link.bytes_down - before) / 1e6
                    self._install(tensors, int(head["version"]), asked, bool(head["state"]["stats_locked"]))
                wait = self.poll_s
                if not head.get("fresh"):
                    self._stop.wait(wait)
            except ConnectionError as exc:
                self.last_link_error = f"weights: {exc}"
                self.link_ok = False
                self.fetch_failures += 1
                self._stop.wait(wait)
                wait = min(wait * 2.0, 5.0)
        link.close()

    def _install(self, tensors: dict[str, np.ndarray], version: int, asked_ts: float, locked: bool) -> None:
        """Write the new weights into the spare copy, then swap the two between plans.

        NOTE for Daniel: this is the one piece that touches the planning path. A plan that started before the swap
        finishes on the old copy; the next one uses the new copy. The spare copy is only written while no plan runs.
        """
        t0 = time.perf_counter()
        own = self._standby.state_dict()
        if set(own) != set(tensors):
            self.error = "the learner's network has different parts than this side's"
            return
        state = {k: torch.from_numpy(np.array(v)).to(dtype=own[k].dtype) for k, v in tensors.items()}
        self._idle.wait(timeout=0.2)
        self._standby.load_state_dict(state, strict=True)
        self._idle.wait(timeout=0.2)
        self.infer_policy, self._standby = self._standby, self.infer_policy
        self.weights_version, self.weights_taken_ts, self.stats_locked = version, asked_ts, locked
        self.last_install_ms = (time.perf_counter() - t0) * 1000.0
