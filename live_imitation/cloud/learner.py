"""The learner that runs on the rented GPU: receives episodes, trains the paper's network, hands out weights.

Paper settings (Appendix A.2 and their learner code): batch 960, Adam 3e-4 on the encoder and AdamW 3e-4 on the
planner, no gradient clipping, no weight averaging, a new set of weights after every block of 5 steps.

It listens on 127.0.0.1 only. The Mac reaches it through an SSH tunnel, and must also present a shared token.

Requests (see wire.py), each answered with the learner's state:
    hello    {token}                      must be first on every connection
    episode  {session, episode_id, ...}   + states, actions, learn, images (frames of the learn ticks only)
    weights  {have}                       + every tensor of the network, if a newer block exists
    status / save / shutdown
"""
from __future__ import annotations

import hmac
import json
import queue
import socketserver
import threading
import time
from pathlib import Path

import numpy as np
import torch

from live_imitation.buffer import extract_human_chunks
from live_imitation.cloud import wire
from live_imitation.resnet_policy import make_policy

HALF_ABOVE = 4096   # tensors with more numbers than this travel in half precision; the small ones (scaling) stay exact


class FrameBuffer:
    """Raw frames of the ticks to learn from, with their joints, 5-slot chunks and masks, on the training device."""

    def __init__(self, capacity: int, device: torch.device, frame_hw: int = 140, horizon: int = 5):
        self.capacity, self.device, self.horizon = int(capacity), device, horizon
        self.frames = torch.empty((self.capacity, 2, frame_hw, frame_hw, 3), dtype=torch.uint8, device=device)
        self.states = torch.empty((self.capacity, 6), dtype=torch.float32, device=device)
        self.chunks = torch.empty((self.capacity, horizon, 6), dtype=torch.float32, device=device)
        self.masks = torch.empty((self.capacity, horizon), dtype=torch.float32, device=device)
        self.size = self._ptr = self.success_episodes = 0
        self._lock = threading.Lock()

    def add(self, states: np.ndarray, actions: np.ndarray, learn: np.ndarray, images: np.ndarray) -> int:
        """`images` holds one frame pair per learn tick, in order. Chunks are cut exactly as the Mac's buffer cuts them."""
        idx, q, chunks, masks = extract_human_chunks(states, actions, learn, horizon=self.horizon)
        m = len(idx)
        if m != len(images):
            raise ValueError(f"{len(images)} frames sent for {m} learn ticks")
        if m == 0:
            return 0
        keep = slice(max(0, m - self.capacity), m)
        rows = (torch.arange(keep.stop - keep.start) + self._ptr) % self.capacity
        with self._lock:
            self.frames[rows] = torch.from_numpy(np.ascontiguousarray(images[keep])).to(self.device)
            self.states[rows] = torch.from_numpy(q[keep]).to(self.device)
            self.chunks[rows] = torch.from_numpy(chunks[keep]).to(self.device)
            self.masks[rows] = torch.from_numpy(masks[keep]).to(self.device)
            self._ptr = int((self._ptr + len(rows)) % self.capacity)
            self.size = min(self.capacity, self.size + len(rows))
            self.success_episodes += 1
        return m

    def sample(self, batch: int):
        with self._lock:
            ix = torch.randint(0, self.size, (batch,), device=self.device)
            return self.frames[ix], self.states[ix], self.chunks[ix], self.masks[ix]

    def all_states_chunks_masks(self):
        with self._lock:
            n = self.size
            return self.states[:n].cpu().numpy(), self.chunks[:n].cpu().numpy(), self.masks[:n].cpu().numpy()


class CloudLearner:
    def __init__(self, device: torch.device, arch: str = "resnet34", batch_size: int = 960, lr: float = 3e-4,
                 lock_after_episodes: int = 2, steps_per_block: int = 5, capacity: int = 40000,
                 out_dir: Path | None = None, seed: int = 0, full_precision: bool = False):
        torch.manual_seed(seed)
        self.device, self.arch = device, arch
        self.batch_size, self.lr = int(batch_size), float(lr)
        self.lock_after_episodes, self.steps_per_block = int(lock_after_episodes), int(steps_per_block)
        self.out_dir = Path(out_dir) if out_dir else None
        self.policy = make_policy(arch).to(device)
        self.buffer = FrameBuffer(capacity, device)
        self.opt = torch.optim.Adam(self.policy.spatial_head.parameters(), lr=lr)
        self.opt_planner = torch.optim.AdamW(self.policy.denoiser.parameters(), lr=lr, weight_decay=1e-4)
        # Mixed precision, unless the network (the paper's policy) or the caller asks for full precision.
        self.amp = device.type == "cuda" and not (full_precision or getattr(self.policy, "full_precision", False))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self._model_lock = threading.Lock()
        self._ingest: queue.Queue = queue.Queue()
        self._seen: set[tuple[str, int]] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cloud-learner", daemon=True)
        self.stats_locked = False
        self.grad_steps = self.version = self.non_finite_skips = 0
        self.loss_ema: float | None = None
        self.step_ms_ema: float | None = None
        self._train_t0: float | None = None
        self.error: str | None = None

    # ---- what the Mac sees
    def state(self) -> dict:
        elapsed = (time.perf_counter() - self._train_t0) if self._train_t0 else 0.0
        return {"version": self.version, "grad_steps": self.grad_steps, "stats_locked": self.stats_locked,
                "loss_ema": self.loss_ema, "frames": self.buffer.size, "success_episodes": self.buffer.success_episodes,
                "steps_per_sec": (self.grad_steps / elapsed) if elapsed > 1e-3 else 0.0, "step_ms": self.step_ms_ema,
                "non_finite_skips": self.non_finite_skips, "error": self.error, "arch": self.arch,
                "batch_size": self.batch_size, "pending_episodes": self._ingest.qsize()}

    def submit(self, header: dict, arrays: dict) -> bool:
        """Queue an episode. One that was already received (a resend after a dropped connection) is ignored."""
        key = (str(header["session"]), int(header["episode_id"]))
        if key in self._seen:
            return False
        if int(np.asarray(arrays["learn"]).astype(bool).sum()) != len(arrays["images"]):
            raise ValueError("the number of frames does not match the ticks to learn from")
        self._seen.add(key)
        self._ingest.put({k: np.array(arrays[k]) for k in ("states", "actions", "learn", "images")})
        return True

    def snapshot(self) -> tuple[int, dict[str, np.ndarray]]:
        """Every tensor of the network as plain arrays; the large ones in half precision."""
        with self._model_lock:
            version = self.version
            out = {}
            for k, v in self.policy.state_dict().items():
                v = v.detach()
                if v.is_floating_point() and v.numel() > HALF_ABOVE:
                    v = v.half()
                out[k] = v.cpu().numpy()
        return version, out

    def save(self) -> str | None:
        if self.out_dir is None:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self._model_lock:
            torch.save({"model_state_dict": self.policy.state_dict(), "arch": self.arch, "grad_steps": self.grad_steps,
                        "stats_locked": self.stats_locked, "batch_size": self.batch_size, "lr": self.lr},
                       self.out_dir / "policy.pt")
        (self.out_dir / "learner_state.json").write_text(json.dumps(self.state(), indent=2) + "\n")
        return str(self.out_dir / "policy.pt")

    # ---- training
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)

    def _take_in(self) -> None:
        while not self._ingest.empty():
            ep = self._ingest.get_nowait()
            # The recorded action is the leader arm's command for every network. The paper records the follower's
            # measured next position; on this rig the servos trail their command by about 4 degrees, and a network
            # trained on measured positions plans behind its own last command (tested 2026-12-21, DECISIONS.md).
            added = self.buffer.add(ep["states"], ep["actions"], ep["learn"], ep["images"])
            if added and not self.stats_locked and self.buffer.success_episodes >= self.lock_after_episodes:
                q, c, m = self.buffer.all_states_chunks_masks()
                with self._model_lock:
                    self.policy.lock_normalization(q, c, m, min_std=1e-2)
                self.stats_locked = True
                self._train_t0 = time.perf_counter()

    def train_step(self) -> float | None:
        frames, states, chunks, masks = self.buffer.sample(self.batch_size)
        with self._model_lock:
            self.opt.zero_grad(set_to_none=True)
            self.opt_planner.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                loss = self.policy.ddpm_loss(frames, states, chunks, masks)
            if not torch.isfinite(loss):
                self.non_finite_skips += 1
                return None
            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.step(self.opt_planner)
            self.scaler.update()
            self.grad_steps += 1
            if self.grad_steps % self.steps_per_block == 0:
                self.version += 1          # a new block: the next weights request gets these
        return float(loss.detach())

    def _run(self) -> None:
        try:
            self.policy.train()
            while not self._stop.is_set():
                if not self._ingest.empty():
                    self._take_in()
                if not self.stats_locked or self.buffer.size == 0:
                    time.sleep(0.01)
                    continue
                t0 = time.perf_counter()
                val = self.train_step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                self.step_ms_ema = ms if self.step_ms_ema is None else 0.95 * self.step_ms_ema + 0.05 * ms
                if val is not None:
                    self.loss_ema = val if self.loss_ema is None else 0.95 * self.loss_ema + 0.05 * val
        except Exception as exc:   # reported to the Mac in every state reply
            self.error = f"{type(exc).__name__}: {exc}"


def serve(learner: CloudLearner, token: str, host: str = "127.0.0.1", port: int = 8299) -> socketserver.ThreadingTCPServer:
    """Start answering requests in background threads; returns the server (call .shutdown() to stop it)."""
    if not token:
        raise ValueError("refusing to serve without a token (set LI_CLOUD_TOKEN)")

    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            sock = self.request
            sock.setsockopt(6, 1, 1)   # TCP_NODELAY
            try:
                head, _, _ = wire.recv(sock)
                if head.get("op") != "hello" or not hmac.compare_digest(str(head.get("token", "")), token):
                    return                                  # wrong token: close without a word
                wire.send(sock, {"ok": True, "state": learner.state()})
                while True:
                    head, arrays, _ = wire.recv(sock)
                    op = head.get("op")
                    if op == "episode":
                        new = learner.submit(head, arrays)
                        wire.send(sock, {"ok": True, "new": new, "state": learner.state()})
                    elif op == "weights":
                        if learner.version > int(head.get("have", -1)) and learner.stats_locked:
                            version, tensors = learner.snapshot()
                            wire.send(sock, {"ok": True, "fresh": True, "version": version, "state": learner.state()}, tensors)
                        else:
                            wire.send(sock, {"ok": True, "fresh": False, "version": learner.version, "state": learner.state()})
                    elif op == "status":
                        wire.send(sock, {"ok": True, "state": learner.state()})
                    elif op == "save":
                        wire.send(sock, {"ok": True, "saved": learner.save(), "state": learner.state()})
                    elif op == "shutdown":
                        wire.send(sock, {"ok": True, "saved": learner.save(), "state": learner.state()})
                        threading.Thread(target=lambda: (server.shutdown(), server.server_close()), daemon=True).start()   # close the socket too: the main loop watches it to know when to exit
                        return
                    else:
                        wire.send(sock, {"ok": False, "error": f"unknown request {op!r}"})
            except (ConnectionError, OSError, ValueError, KeyError) as exc:
                if not isinstance(exc, wire.WireError) or "closed" not in str(exc):
                    print(f"[learner] connection from {self.client_address} ended: {type(exc).__name__}: {exc}", flush=True)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="cloud-learner-server", daemon=True).start()
    return server
