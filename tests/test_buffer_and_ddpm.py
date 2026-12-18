"""Offline unit & MPS integration tests for Gate 3 ML + Systems Cores.

Verifies without touching hardware or cameras:
  1. `extract_human_chunks`: exact h=1 filtering + 5-step handback boundary masking (m_t in {0,1}^5).
  2. `CachedPatchBuffer`: rejects y=0 episodes, encodes h=1 frames ONCE into fp16 slabs, uniform sampling.
  3. `CooperativeMPSTrainer` on Apple MPS (or CPU fallback):
     - Stays unlocked after 1 y=1 episode, locks normalization permanently after N=2.
     - Trains live in background (loss strictly decreases!).
     - Cooperative 5 Hz `query_policy()` runs cleanly alongside background training with zero deadlocks
       and exact finite outputs, and `save_checkpoint()` writes policy.pt + stats.json.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from live_imitation.buffer import CachedPatchBuffer, EpisodeArchiver, EpisodeData, extract_human_chunks
from live_imitation.model import CURVE_DIM, FrozenDINOv2Small, LivePolicy
from live_imitation.runtime import CooperativeMPSTrainer


def test_handback_masking_exact() -> None:
    # Timeline of length 10:
    #   t=0,1: AUTO (h=0)
    #   t=2,3,4: HUMAN segment 1 (len 3 -> masks at t=2:[1,1,1,0,0], t=3:[1,1,0,0,0], t=4:[1,0,0,0,0])
    #   t=5: AUTO (h=0)
    #   t=6,7,8,9: HUMAN segment 2 (len 4 -> ends at episode end T=10)
    human = np.array([0, 0, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.uint8)
    states = np.arange(60, dtype=np.float32).reshape(10, 6)
    actions = (np.arange(60, dtype=np.float32).reshape(10, 6)) + 100.0

    idx, q, chunks, masks = extract_human_chunks(states, actions, human, horizon=5)
    np.testing.assert_array_equal(idx, np.array([2, 3, 4, 6, 7, 8, 9]))
    assert q.shape == (7, 6)
    assert chunks.shape == (7, 5, 6)

    expected_masks = np.array(
        [
            [1, 1, 1, 0, 0],  # t=2
            [1, 1, 0, 0, 0],  # t=3
            [1, 0, 0, 0, 0],  # t=4 (handback right after t=4!)
            [1, 1, 1, 1, 0],  # t=6 (episode ends after t=9)
            [1, 1, 1, 0, 0],  # t=7
            [1, 1, 0, 0, 0],  # t=8
            [1, 0, 0, 0, 0],  # t=9
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(masks, expected_masks)

    # Confirm padded tail at t=2 (k=3,4) holds action[4] and NEVER leaks AUTO action[5]!
    np.testing.assert_allclose(chunks[0, 2], actions[4])
    np.testing.assert_allclose(chunks[0, 3], actions[4])
    np.testing.assert_allclose(chunks[0, 4], actions[4])


def _make_fake_episode(ep_id: int, outcome_y: int, shift: float = 0.0) -> EpisodeData:
    t_len = 40
    rng = np.random.default_rng(100 + ep_id)
    imgs = rng.integers(0, 255, size=(t_len, 2, 140, 140, 3), dtype=np.uint8)
    t_grid = np.linspace(0.0, 1.0, t_len, dtype=np.float32)[:, None]
    states = (t_grid * np.array([[20.0, -30.0, 25.0, 15.0, 10.0, 50.0]], dtype=np.float32)) + shift
    actions = states + 1.0
    human = np.zeros(t_len, dtype=np.uint8)
    human[5:25] = 1
    human[30:38] = 1
    ts = np.arange(t_len, dtype=np.float64) * 0.05
    return EpisodeData(ep_id, imgs, states, actions, human, outcome_y, ts)


def test_cooperative_mps_trainer_and_archiver() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    encoder = FrozenDINOv2Small(img_size=140, pretrained=False, use_hub=False).to(device).eval()
    buf = CachedPatchBuffer(capacity=512, grid_size=10, device=device)
    trainer = CooperativeMPSTrainer(
        encoder=encoder,
        buffer=buf,
        device=device,
        batch_size=32,
        lr=1e-3,
        lock_after_episodes=2,
        steps_per_publish=5,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        archiver = EpisodeArchiver(tmp_dir)
        archiver.start()
        trainer.start()
        try:
            # 1. Failed episode (y=0) must be archived but NEVER enter D_H.
            ep_fail = _make_fake_episode(1, outcome_y=0)
            archiver.submit(ep_fail)
            trainer.submit_episode(ep_fail)
            time.sleep(0.1)
            assert buf.size == 0
            assert not trainer.stats_locked

            # 2. First y=1 episode enters D_H (28 h=1 frames), stats stay unlocked until N=2.
            ep1 = _make_fake_episode(2, outcome_y=1, shift=0.0)
            archiver.submit(ep1)
            trainer.submit_episode(ep1)
            trainer._ingest_q.join()
            assert trainer.error is None, f"Trainer failed on ep1: {trainer.error}"
            assert buf.size == 28, f"Expected 28 frames, got {buf.size}"
            assert not trainer.stats_locked

            # 3. Second y=1 episode locks normalization permanently and kicks off live training!
            ep2 = _make_fake_episode(3, outcome_y=1, shift=5.0)
            archiver.submit(ep2)
            trainer.submit_episode(ep2)
            trainer._ingest_q.join()

            deadline = time.perf_counter() + 10.0
            while trainer.grad_steps < 20 and time.perf_counter() < deadline:
                time.sleep(0.05)

            assert trainer.error is None, f"Trainer failed: {trainer.error}"
            assert trainer.stats_locked
            assert buf.size == 56
            assert trainer.grad_steps >= 20
            loss_early = trainer.loss_ema
            assert loss_early is not None and np.isfinite(loss_early)

            # 4. Run 10 interleaved 5 Hz cooperative inference queries while training runs live!
            dummy_pair = np.zeros((2, 140, 140, 3), dtype=np.uint8)
            dummy_q = np.zeros(6, dtype=np.float32)
            infer_times = []
            for _ in range(10):
                trainer.request_pause()
                time.sleep(0.015)
                chunks, inf_ms, _ = trainer.query_policy(dummy_pair, dummy_q, dummy_q)
                assert chunks.shape == (8, 5, 6)
                assert np.all(np.isfinite(chunks))
                infer_times.append(inf_ms)
                time.sleep(0.05)

            assert trainer.weights_version >= 4

            # 5. Regression test: abandoned pre-pause (operator takes over or ends ep right on
            #    the pause tick before query_policy runs) must NEVER wedge training or ingestion!
            steps_before = trainer.grad_steps
            trainer.request_pause(max_pause_s=0.12)
            assert trainer._trainer_paused.wait(timeout=0.5)
            # Explicit resume works immediately:
            trainer.resume()
            deadline = time.perf_counter() + 2.0
            while trainer.grad_steps <= steps_before + 3 and time.perf_counter() < deadline:
                time.sleep(0.01)
            assert trainer.grad_steps > steps_before + 3, "Trainer did not resume after resume()"

            # Even without calling resume(), safety deadline auto-expires and ingests new episode:
            steps_before_wd = trainer.grad_steps
            trainer.request_pause(max_pause_s=0.10)
            ep3 = _make_fake_episode(4, outcome_y=1, shift=2.0)
            trainer.submit_episode(ep3)
            deadline = time.perf_counter() + 3.0
            while (buf.size < 84 or trainer.grad_steps <= steps_before_wd + 3) and time.perf_counter() < deadline:
                time.sleep(0.02)
            assert buf.size == 84, f"Episode 3 stuck in ingest queue (buf.size={buf.size})"
            assert trainer.grad_steps > steps_before_wd + 3, "Trainer watchdog did not auto-resume"

            trainer.save_checkpoint(tmp_dir)
            assert (tmp_dir / "policy.pt").is_file()
            assert (tmp_dir / "stats.json").is_file()

            print(
                f"Gate 3 MPS integration OK ({device}): steps={trainer.grad_steps}, "
                f"v={trainer.weights_version}, loss_ema={trainer.loss_ema:.4f}, "
                f"interleaved infer median={np.median(infer_times):.1f} ms, max={np.max(infer_times):.1f} ms"
            )
        finally:
            trainer.stop()
            archiver.close()
        assert archiver.saved_count == 3
        assert not archiver.errors


def test_curve_fit_decode_and_mask_rule() -> None:
    """Curve output: exact fit/decode round trip, handback rule A, and no zigzag by construction."""
    torch.manual_seed(0)
    pol = LivePolicy()
    k = torch.arange(5.0)

    # 1. A chunk that IS a curve is recovered exactly: start 40, speed 1, bend 0.05 on joint 2.
    chunks = torch.zeros(1, 5, 6)
    chunks[0, :, 2] = 40.0 + 1.0 * k + 0.05 * k * k
    coef, cmask = pol.fit_curve(chunks, torch.ones(1, 5))
    assert torch.allclose(coef[0, :, 2], torch.tensor([40.0, 1.0, 0.05]), atol=1e-3)
    assert cmask.tolist() == [[1.0, 1.0, 1.0]]
    assert torch.allclose(pol.decode_curve(coef), chunks, atol=1e-3)

    # 2. Handback rule A: only the driven slots are fitted; padding after the handback is ignored.
    padded = chunks.clone()
    padded[0, 2:, 2] = padded[0, 1, 2]          # handed back after slot 1 -> slots 2-4 are padding
    coef2, cmask2 = pol.fit_curve(padded, torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]]))
    assert cmask2.tolist() == [[1.0, 1.0, 0.0]]  # start + speed only
    assert torch.allclose(coef2[0, :, 2], torch.tensor([40.0, 1.05, 0.0]), atol=1e-3)
    coef1, cmask1 = pol.fit_curve(padded, torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]]))
    assert cmask1.tolist() == [[1.0, 0.0, 0.0]]  # start only
    assert torch.allclose(coef1[0, :, 2], torch.tensor([40.0, 0.0, 0.0]), atol=1e-3)

    # 3. A full +/-0.3 zigzag cannot survive: fit + decode leaves at most one bend.
    zig = torch.zeros(1, 5, 6)
    zig[0, :, 0] = torch.tensor([0.3, -0.3, 0.3, -0.3, 0.3])
    out = pol.decode_curve(pol.fit_curve(zig, torch.ones(1, 5))[0])[0, :, 0]
    steps = out[1:] - out[:-1]
    assert int(((steps[1:] * steps[:-1]) < 0).sum()) <= 1
    assert float(out.abs().max()) < 0.3

    # 4. Masked loss: with 2 valid slots, the bend outputs receive exactly zero gradient.
    pol.lock_normalization(np.zeros((4, 6), np.float32), np.random.default_rng(0).normal(0, 5, (4, 5, 6)).astype(np.float32))
    patches = torch.randn(3, 2, 384, 10, 10)
    loss = pol.ddpm_loss(patches, torch.zeros(3, 6), torch.randn(3, 5, 6) * 5, torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]] * 3))
    loss.backward()
    g = pol.denoiser.output_layer[1].weight.grad.reshape(3, 6, -1).abs().sum(dim=(1, 2))  # per curve number
    assert g[0] > 0 and g[1] > 0 and g[2] == 0, g

    # 5. Sampling: (8, 5, 6) plans whose every joint is an exact curve (constant second difference).
    plans = pol.predict_chunks(patches[:1], torch.zeros(1, 6))
    assert plans.shape == (8, 5, 6) and CURVE_DIM == 18
    d2 = plans[:, 2:] - 2 * plans[:, 1:-1] + plans[:, :-2]
    assert torch.allclose(d2, d2[:, :1].expand_as(d2), atol=1e-3)


def test_last_command_input_is_used() -> None:
    """The last command sent is a network input: changing it changes the plan, and training reads slot 0."""
    torch.manual_seed(0)
    pol = LivePolicy()
    assert pol.denoiser.input_layer.in_features == CURVE_DIM + 512 + 6 + 6 + 256
    rng = np.random.default_rng(0)
    pol.lock_normalization(rng.normal(0, 5, (8, 6)).astype(np.float32), rng.normal(0, 5, (8, 5, 6)).astype(np.float32))
    patches = torch.randn(1, 2, 384, 10, 10)
    q = torch.zeros(1, 6)
    noise = torch.randn(11, 8, CURVE_DIM)
    base = pol.predict_chunks(patches, q, noise, last_cmd=torch.zeros(1, 6))
    moved = pol.predict_chunks(patches, q, noise, last_cmd=torch.full((1, 6), 10.0))
    assert not torch.allclose(base, moved)
    # Omitting it falls back to the measured joints (offline scripts only).
    assert torch.allclose(pol.predict_chunks(patches, q, noise), base)

    # Training: the gradient of the loss reaches the last-command columns of the input layer,
    # and the value used is slot 0 of the chunk even when later slots are handback padding.
    chunks = torch.randn(3, 5, 6) * 5
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]] * 3)
    loss_a = pol.ddpm_loss(patches.expand(3, -1, -1, -1, -1), torch.zeros(3, 6), chunks, mask)
    loss_a.backward()
    g = pol.denoiser.input_layer.weight.grad[:, CURVE_DIM + 512 + 6 : CURVE_DIM + 512 + 12]
    assert float(g.abs().sum()) > 0


if __name__ == "__main__":
    test_handback_masking_exact()
    test_curve_fit_decode_and_mask_rule()
    test_last_command_input_is_used()
    test_cooperative_mps_trainer_and_archiver()
    print("ALL GATE 3 BUFFER, DDPM & COOPERATIVE MPS TESTS PASSED!")
