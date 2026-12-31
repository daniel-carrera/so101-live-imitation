"""Gate 3 Core #1: Replay Buffer (h=1 & y=1), 5-Step Handback Masking, Cached DINOv2 Patches,
and Async Disk Episode Archiver.

Matches Stanford Live Imitation (Appendix A.2):
  - Only operator-controlled steps (h_t = 1) from successful episodes (y = 1) enter D_H.
  - Each target chunk A_t = (a_t .. a_{t+4}) is truncated at the end of the operator's
    continuous control segment via binary mask m_t in {0, 1}^5 so the policy never trains
    across an h=1 -> h=0 handback seam or past episode termination.
  - Frames are batch-encoded ONCE through FrozenDINOv2Small right after y=1 commit and
    cached as fp16 [2, 384, 10, 10] spatial patches in a pre-allocated unified RAM slab.
  - Sampling is uniform over D_H (exact Stanford Algorithm 1).
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class EpisodeData:
    episode_id: int
    images: np.ndarray   # uint8 (T, 2, 140, 140, 3)
    states: np.ndarray   # float32 (T, 6)
    actions: np.ndarray  # float32 (T, 6) — Decision 2.2B clamped cmd_t
    human: np.ndarray    # uint8 (T,) — 1 if HUMAN, 0 otherwise
    outcome_y: int       # 1 = success, 0 = fail/abort
    timestamps: np.ndarray  # float64 (T,)
    loads_pct: np.ndarray | None = None    # float32 (T, 6) signed STS3215 Present_Load (%)
    currents_ma: np.ndarray | None = None  # float32 (T, 6) STS3215 Present_Current (mA)
    # Raw network output at each policy query (P = number of queries in the episode), archive only:
    plan_ticks: np.ndarray | None = None   # int32 (P,) row index of the tick the plan was made on
    plan_chunks: np.ndarray | None = None  # float32 (P, 8, 5, 6) all candidates, slots 0-4, before any executor processing
    plan_choice: np.ndarray | None = None  # int8 (P,) which of the 8 candidates the executor picked
    keep: np.ndarray | None = None         # uint8 (T,) 1 on network-driven ticks the person approved with 'k'
    learn: np.ndarray | None = None        # uint8 (T,) the person's marks from the review window, if the episode was reviewed
    review_s: float | None = None          # seconds the person spent reviewing it
    targets: np.ndarray | None = None      # float32 (T, 6) what each tick aimed for; `actions` is what was sent (they differ under a goal time)
    third: np.ndarray | None = None        # uint8 (T, 140, 140, 3) a third camera's view, archive only: the network never sees it


HUMAN_SUCCESS, APPROVED = "human_success", "approved"


def training_ticks(human: np.ndarray, keep: np.ndarray | None, outcome_y: int, rule: str = HUMAN_SUCCESS,
                   learn: np.ndarray | None = None) -> np.ndarray:
    """Which ticks of an episode the network learns from: uint8 (T,).

    human_success  the person's driving, in episodes marked successful (h=1 & y=1).
    approved       the person's driving plus the network's driving they approved with 'k', in any episode.
                   If the episode failed while such a stretch was still going, that last stretch is left out:
                   it led straight into the failure.
                   An episode the person reviewed (`learn` given) uses their marks as they are.
    """
    human = np.asarray(human, dtype=np.uint8)
    if rule == HUMAN_SUCCESS:
        return human if outcome_y == 1 else np.zeros_like(human)
    if rule != APPROVED:
        raise ValueError(f"unknown learning rule {rule!r}")
    if learn is not None:
        return np.asarray(learn, dtype=np.uint8)
    learn = human | (np.asarray(keep, dtype=np.uint8) if keep is not None else 0)
    if outcome_y != 1 and len(learn) and learn[-1]:
        learn = learn.copy()
        off = np.flatnonzero(learn == 0)
        learn[(off[-1] + 1 if len(off) else 0):] = 0
    return learn


# =============================================================================
# 1. ML CORE — Pure NumPy handback-masked chunk extraction (unit-tested offline)
# =============================================================================


def extract_human_chunks(
    states: np.ndarray,
    actions: np.ndarray,
    human: np.ndarray,
    horizon: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract all valid h_t == 1 training indices with 5-step handback-truncated chunks & masks.

    Returns:
      indices: int64 (M,)          — frame indices into the episode where human[t] == 1
      q_out:   float32 (M, 6)      — follower joint positions at those indices
      chunks:  float32 (M, H, 6)   — action chunks padded with last valid action after mask=0
      masks:   float32 (M, H)      — 1.0 while continuously inside the same h=1 segment, else 0.0
    """
    t_len = len(human)
    if t_len == 0:
        empty_i = np.zeros((0,), dtype=np.int64)
        return (
            empty_i,
            np.zeros((0, 6), dtype=np.float32),
            np.zeros((0, horizon, 6), dtype=np.float32),
            np.zeros((0, horizon), dtype=np.float32),
        )

    h_indices = np.flatnonzero(human == 1).astype(np.int64)
    m = len(h_indices)
    if m == 0:
        return (
            h_indices,
            np.zeros((0, 6), dtype=np.float32),
            np.zeros((0, horizon, 6), dtype=np.float32),
            np.zeros((0, horizon), dtype=np.float32),
        )

    q_out = states[h_indices].astype(np.float32, copy=True)
    chunks = np.empty((m, horizon, 6), dtype=np.float32)
    masks = np.zeros((m, horizon), dtype=np.float32)

    for row, t in enumerate(h_indices):
        last_valid = actions[t]
        still_human = True
        for k in range(horizon):
            idx = int(t) + k
            if still_human and idx < t_len and human[idx] == 1:
                last_valid = actions[idx]
                chunks[row, k] = last_valid
                masks[row, k] = 1.0
            else:
                still_human = False
                # Pad invalid tail with last valid action so normalization stays finite;
                # masked MSE multiplies these slots by 0.0.
                chunks[row, k] = last_valid
                masks[row, k] = 0.0

    return h_indices, q_out, chunks, masks


# =============================================================================
# 2. PRE-ALLOCATED UNIFIED-RAM REPLAY BUFFER (fp16 cached DINOv2 patches)
# =============================================================================


class CachedPatchBuffer:
    """Thread-safe circular replay buffer holding cached fp16 DINOv2 patches + chunks + masks."""

    def __init__(
        self,
        capacity: int = 16000,
        grid_size: int = 10,
        embed_dim: int = 384,
        horizon: int = 5,
        device: torch.device | str = "mps",
    ):
        self.capacity = int(capacity)
        self.horizon = int(horizon)
        self.device = torch.device(device)

        self._lock = threading.Lock()
        self.size = 0
        self._write_ptr = 0
        self.total_added = 0
        self.success_episodes = 0
        self.learn_rule = HUMAN_SUCCESS   # which ticks are learned from: see training_ticks

        # Pre-allocate slabs directly on unified memory (16k frames * 150 KB ~= 2.3 GiB).
        self.patches = torch.empty(
            (self.capacity, 2, embed_dim, grid_size, grid_size),
            dtype=torch.float16,
            device=self.device,
        )
        self.states = torch.empty((self.capacity, 6), dtype=torch.float32, device=self.device)
        self.chunks = torch.empty((self.capacity, horizon, 6), dtype=torch.float32, device=self.device)
        self.masks = torch.empty((self.capacity, horizon), dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def encode_and_add(
        self,
        episode: EpisodeData,
        encoder,
        encode_batch_views: int = 64,
    ) -> int:
        """Pick the ticks to learn from (training_ticks), batch-encode their frames ONCE through FrozenDINOv2Small, and append."""
        learn = training_ticks(episode.human, episode.keep, episode.outcome_y, self.learn_rule, episode.learn)
        h_indices, q_np, chunks_np, masks_np = extract_human_chunks(
            episode.states, episode.actions, learn, horizon=self.horizon
        )
        m = len(h_indices)
        if m == 0:
            return 0

        # Batch-encode ONLY the M human-controlled frames (2 views per frame -> 2*M views).
        imgs_h = episode.images[h_indices]  # (M, 2, 140, 140, 3) uint8
        views = imgs_h.reshape(m * 2, imgs_h.shape[2], imgs_h.shape[3], 3)
        patch_parts: list[torch.Tensor] = []
        for start in range(0, m * 2, encode_batch_views):
            batch_u8 = torch.from_numpy(views[start : start + encode_batch_views]).to(self.device)
            feats = encoder.encode_views(batch_u8).to(dtype=torch.float16)
            patch_parts.append(feats)
        patches_all = torch.cat(patch_parts, dim=0).reshape(
            m, 2, encoder.embed_dim, encoder.grid_size, encoder.grid_size
        )

        q_t = torch.from_numpy(q_np).to(self.device)
        c_t = torch.from_numpy(chunks_np).to(self.device)
        m_t = torch.from_numpy(masks_np).to(self.device)

        self.add_preencoded(patches_all, q_t, c_t, m_t)
        return m

    def add_preencoded(
        self,
        patches: torch.Tensor,
        states: torch.Tensor,
        chunks: torch.Tensor,
        masks: torch.Tensor,
    ) -> None:
        """Write already-encoded tensors into the circular slab under lock."""
        m = int(patches.shape[0])
        if m == 0:
            return
        with self._lock:
            if m >= self.capacity:
                # Keep the most recent `capacity` frames if a single huge episode exceeds capacity.
                patches = patches[-self.capacity :]
                states = states[-self.capacity :]
                chunks = chunks[-self.capacity :]
                masks = masks[-self.capacity :]
                m = self.capacity

            first = min(m, self.capacity - self._write_ptr)
            end = self._write_ptr + first
            self.patches[self._write_ptr : end].copy_(patches[:first])
            self.states[self._write_ptr : end].copy_(states[:first])
            self.chunks[self._write_ptr : end].copy_(chunks[:first])
            self.masks[self._write_ptr : end].copy_(masks[:first])

            rem = m - first
            if rem > 0:
                self.patches[:rem].copy_(patches[first:])
                self.states[:rem].copy_(states[first:])
                self.chunks[:rem].copy_(chunks[first:])
                self.masks[:rem].copy_(masks[first:])

            self._write_ptr = (self._write_ptr + m) % self.capacity
            self.size = min(self.capacity, self.size + m)
            self.total_added += m
            self.success_episodes += 1

    def get_all_states_and_actions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return all currently buffered states and step-0 actions for Decision 1.3B stats lock."""
        with self._lock:
            n = self.size
            q = self.states[:n].detach().cpu().numpy()
            a = self.chunks[:n, 0, :].detach().cpu().numpy()
        return q, a

    def get_all_states_chunks_masks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return all buffered states, full 5-slot chunks and handback masks for the scaling lock."""
        with self._lock:
            n = self.size
            q = self.states[:n].detach().cpu().numpy()
            c = self.chunks[:n].detach().float().cpu().numpy()
            m = self.masks[:n].detach().float().cpu().numpy()
        return q, c, m

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniform sampling over D_H (exact Stanford Algorithm 1)."""
        with self._lock:
            n = self.size
            if n == 0:
                raise RuntimeError("Cannot sample from empty replay buffer")
            idx = torch.randint(0, n, (batch_size,), device=self.device)
            return (
                self.patches[idx],
                self.states[idx],
                self.chunks[idx],
                self.masks[idx],
            )


# =============================================================================
# 3. ASYNC EPISODE DISK ARCHIVER (never blocks 20 Hz control loop)
# =============================================================================


class EpisodeArchiver:
    """Background worker writing every finished episode (y=1 and y=0) to compressed .npz."""

    def __init__(self, session_dir: Path):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue[EpisodeData | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, name="episode-archiver", daemon=True)
        self.saved_count = 0
        self.errors: list[str] = []

    def start(self) -> None:
        self._thread.start()

    def submit(self, ep: EpisodeData) -> None:
        self._q.put(ep)

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            try:
                out = self.session_dir / f"ep_{item.episode_id:04d}_y{item.outcome_y}.npz"
                payload = dict(
                    episode_id=np.int32(item.episode_id),
                    outcome_y=np.int8(item.outcome_y),
                    images=item.images,
                    states=item.states,
                    actions=item.actions,
                    human=item.human,
                    timestamps=item.timestamps,
                )
                if item.keep is not None:
                    payload["keep"] = item.keep
                if item.targets is not None:
                    payload["targets"] = item.targets
                if item.third is not None:
                    payload["third"] = item.third
                if item.learn is not None:
                    payload["learn"] = item.learn
                    payload["review_s"] = np.float32(item.review_s or 0.0)
                if item.loads_pct is not None:
                    payload["loads_pct"] = item.loads_pct
                if item.currents_ma is not None:
                    payload["currents_ma"] = item.currents_ma
                if item.plan_ticks is not None:
                    payload["plan_ticks"] = item.plan_ticks
                    payload["plan_chunks"] = item.plan_chunks
                    payload["plan_choice"] = item.plan_choice
                np.savez_compressed(out, **payload)
                self.saved_count += 1
            except Exception as exc:
                self.errors.append(f"ep_{item.episode_id}: {exc}")
            finally:
                self._q.task_done()

    def close(self, timeout_s: float = 15.0) -> None:
        self._q.put(None)
        self._thread.join(timeout=timeout_s)
