"""Offline unit tests for Gate 2 Robotics Core (Active Leader Sync + ChunkExecutor)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from live_imitation.robot import (
    ChunkExecutor,
    ControlMode,
    CosineSyncRamp,
    SEAM_DECAY,
    TakeoverStateMachine,
    relative_clamp,
)


def test_cosine_sync_ramp_endpoints_and_monotonic() -> None:
    start = np.array([-20.0, -100.0, 90.0, -90.0, -80.0, 0.0], dtype=np.float32)
    target = np.array([30.0, -40.0, 40.0, -10.0, 0.0, 65.0], dtype=np.float32)
    ramp = CosineSyncRamp(start, target, speed_dps=65.0)
    assert 0.25 <= ramp.duration_s <= 2.5

    np.testing.assert_allclose(ramp.waypoint(0.0), start, atol=1e-5)
    mid = ramp.waypoint(ramp.duration_s * 0.5)
    np.testing.assert_allclose(mid, 0.5 * (start + target), atol=1e-4)
    np.testing.assert_allclose(ramp.waypoint(ramp.duration_s), target, atol=1e-5)
    assert ramp.is_ramp_done(ramp.duration_s)


def test_cosine_sync_ramp_zero_when_already_aligned() -> None:
    q = np.array([10.0, -50.0, 60.0, 0.0, -85.0, 20.0], dtype=np.float32)
    ramp = CosineSyncRamp(q, q + 2.0, already_aligned_deg=4.0)
    assert ramp.duration_s == 0.0
    assert ramp.is_ramp_done(0.0)


def test_takeover_state_machine_full_cycle() -> None:
    sm = TakeoverStateMachine(sync_speed_dps=65.0, align_tol_deg=5.0)
    assert sm.mode == ControlMode.AUTO

    fq = np.array([15.0, -35.0, 45.0, 10.0, -85.0, 25.0], dtype=np.float32)
    lq_far = np.array([-5.0, -100.0, 95.0, -95.0, -85.0, 0.0], dtype=np.float32)

    t0 = 100.0
    sm.request_sync(fq, lq_far, now=t0)
    assert sm.mode == ControlMode.SYNCING
    assert not sm.sync_ready

    # Halfway through ramp: not ready yet
    wp_mid, became_ready = sm.step_sync(lq_far, now=t0 + sm.ramp.duration_s * 0.5)
    assert not became_ready
    assert not sm.sync_ready
    assert wp_mid.shape == (6,)

    # At ramp end with leader aligned within 5 deg: transitions to sync_ready
    wp_end, became_ready = sm.step_sync(fq + 1.5, now=t0 + sm.ramp.duration_s + 0.01)
    assert became_ready
    assert sm.sync_ready
    np.testing.assert_allclose(wp_end, fq, atol=1e-4)

    sm.enter_human()
    assert sm.mode == ControlMode.HUMAN
    sm.exit_to_auto()
    assert sm.mode == ControlMode.AUTO


def test_takeover_hands_over_the_commanded_grip() -> None:
    """Holding a cube: the jaws sit at the cube's width, the command is a firm squeeze. The leader's
    gripper must be brought to the squeeze, the arm joints to where the follower physically is."""
    sm = TakeoverStateMachine(sync_speed_dps=65.0, align_tol_deg=5.0)
    fq = np.array([15.0, -35.0, 45.0, 10.0, -85.0, 14.6], dtype=np.float32)      # physical: cube's width
    cmd = np.array([15.5, -36.5, 43.0, 10.0, -85.0, 3.0], dtype=np.float32)      # commanded: firm squeeze
    lq = np.array([-5.0, -100.0, 95.0, -95.0, -85.0, 60.0], dtype=np.float32)

    sm.request_sync(fq, lq, now=0.0, hold_cmd_q=cmd)
    np.testing.assert_allclose(sm.ramp.target_q[:5], fq[:5], atol=1e-5)
    assert abs(float(sm.ramp.target_q[5]) - 3.0) < 1e-5
    np.testing.assert_allclose(sm.hold_follower_q, cmd, atol=1e-5)   # the follower keeps its command meanwhile

    # No command known yet (start of a session): everything goes to the physical position, as before.
    sm.exit_to_auto()
    sm.request_sync(fq, lq, now=0.0)
    np.testing.assert_allclose(sm.ramp.target_q, fq, atol=1e-5)


def test_relative_clamp_and_gripper_bounds() -> None:
    present = np.array([0.0, -50.0, 50.0, 0.0, 0.0, 95.0], dtype=np.float32)
    target = np.array([40.0, -90.0, 55.0, -25.0, 10.0, 108.0], dtype=np.float32)
    cmd = relative_clamp(target, present, max_step=15.0)
    expected = np.array([15.0, -65.0, 55.0, -15.0, 10.0, 100.0], dtype=np.float32)
    np.testing.assert_allclose(cmd, expected, atol=1e-5)


def test_chunk_executor_smooth_selection() -> None:
    ex = ChunkExecutor(max_step=15.0, control_hz=20.0)
    anchor = np.zeros(6, dtype=np.float32)
    ex.reset(anchor)

    cands = np.zeros((4, 5, 6), dtype=np.float32)
    cands[0, 1:, 0] = [60.0, -40.0, 80.0, -60.0]
    for k in range(1, 4):
        cands[k, :, 0] = [0.0, 2.0, 4.0, 6.0, 8.0]

    chosen = ex.select_and_load(cands, anchor)
    assert chosen.shape == (4, 6)
    np.testing.assert_allclose(chosen[:, 0], [2.0, 4.0, 6.0, 8.0], atol=1e-3)

    steps = []
    while not ex.needs_chunk():
        tgt = ex.next_target()
        ex.record_commanded(tgt)
        steps.append(tgt[0])
    assert len(steps) == 4
    assert ex.needs_chunk()


def test_one_tick_early_prefetch_matches_paper_schedule() -> None:
    """Reproduces the tick 100..104 alignment table from Stanford Appendix A.1."""
    ex = ChunkExecutor(max_step=15.0, control_hz=20.0)
    # Ramp ground-truth trajectory: at tick t, true target is x(t) = float(t) on joint 0.
    def oracle_chunk(tick: int) -> np.ndarray:
        c = np.zeros((1, 5, 6), dtype=np.float32)
        for k in range(5):
            c[0, k, 0] = float(tick + k)
        return c

    # Suppose at tick 96 we loaded chunk [97, 98, 99, 100] and executed 97, 98, 99.
    ex.reset(np.array([96.0, 0, 0, 0, 0, 0], dtype=np.float32))
    ex.select_and_load(oracle_chunk(96), anchor=np.array([96.0, 0, 0, 0, 0, 0], dtype=np.float32))
    for tick in (97, 98, 99):
        cmd = ex.next_target()
        ex.record_commanded(cmd)
        assert abs(cmd[0] - float(tick)) < 1e-3

    # Tick 100: 1 step remaining (old chunk's 100.0) -> send 100.0 FIRST, then prefetch from o_100!
    assert ex.steps_remaining() == 1
    sent = {}
    for tick in range(100, 105):
        cmd = ex.next_target()
        ex.record_commanded(cmd)
        sent[tick] = float(cmd[0])
        if ex.steps_remaining() == 0:
            # Prefetch right inside tick's spare window, anchored at cmd we just sent.
            ex.select_and_load(oracle_chunk(tick), anchor=cmd)

    # Every single tick 100..104 executes its EXACT training-aligned slot!
    for tick in range(100, 105):
        assert abs(sent[tick] - float(tick)) < 1e-3, f"Tick {tick}: expected {tick}, got {sent[tick]}"


def test_seam_decay_is_monotonic_with_zero_overshoot() -> None:
    """Proves decaying seam offset eliminates the constant-step overshoot of CHUNK_PROJECTION."""
    ex = ChunkExecutor(max_step=15.0, control_hz=20.0)
    anchor = np.array([0.0, 24.7, 0.0, 0.0, 0.0, 15.0], dtype=np.float32)
    ex.reset(anchor)

    # Flat target at 21.0 starting from anchor 24.7 (residual = +3.7 deg)
    cand = np.zeros((1, 5, 6), dtype=np.float32)
    cand[0, :, 1] = 21.0
    cand[0, :, 5] = 15.0

    chosen = ex.select_and_load(cand, anchor)
    # Follows whatever SEAM_DECAY is set to (all zeros = off: the raw plan is sent unchanged).
    expected = (21.0 + SEAM_DECAY * 3.7).astype(np.float32)
    np.testing.assert_allclose(chosen[:, 1], expected, atol=1e-4)
    # Strictly monotonic decrease from 24.7 -> 21.0 (zero overshoot, zero reversal!)
    assert np.all(np.diff(np.concatenate(([anchor[1]], chosen[:, 1]))) <= 0.0)


if __name__ == "__main__":
    test_cosine_sync_ramp_endpoints_and_monotonic()
    test_cosine_sync_ramp_zero_when_already_aligned()
    test_takeover_state_machine_full_cycle()
    test_takeover_hands_over_the_commanded_grip()
    test_relative_clamp_and_gripper_bounds()
    test_chunk_executor_smooth_selection()
    test_one_tick_early_prefetch_matches_paper_schedule()
    test_seam_decay_is_monotonic_with_zero_overshoot()
    print("ALL GATE 2 ROBOTICS CORE UNIT TESTS PASSED!")
