"""The arm's geometry and the push view's numbers, with no arm, no camera and no window.

    python tests/test_push_view.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from live_imitation.arm_model import ARM_JOINTS, ArmModel, angles_off_axis
from live_imitation.push_view import (GREEN, GREY, RED, MIN_PUSH, PushScene, PushView, fit_port, push_colour,
                                      readout_text)

POSE = np.array([-2.9, 2.4, 24.4, 51.5, 102.3, 4.7])      # the insertion pose of the 28 Dec demonstrations


def test_meshes_exist(model: ArmModel) -> None:
    missing = [v.mesh.name for vis in model.visuals.values() for v in vis if not v.mesh.is_file()]
    assert not missing, f"meshes missing from assets/so101_paraflex (see SOURCE.md there): {missing}"


def test_jacobian_matches_small_moves(model: ArmModel) -> None:
    jac, eps = model.jacobian(POSE), 1e-4
    for i in range(5):
        step = np.zeros(6)
        step[i] = eps
        moved = (model.tip(POSE + step) - model.tip(POSE - step)) / (2 * np.radians(eps))
        assert np.allclose(jac[:, i], moved, atol=1e-7), ARM_JOINTS[i]


def test_grasp_point_is_in_front_and_low(model: ArmModel) -> None:
    tip = model.tip(POSE)
    assert 0.25 < tip[0] < 0.35 and abs(tip[1]) < 0.03 and 0.0 < tip[2] < 0.08, tip


def test_lead_and_push_are_inverse(model: ArmModel) -> None:
    for axis in ([1.0, 0.0, 0.0], [0.99, -0.14, 0.0], [0.7, 0.1, 0.7]):
        lead = model.lead_for_push(POSE, np.array(axis))
        push = model.push_direction(POSE, lead)
        assert np.allclose(push / np.linalg.norm(push), np.array(axis) / np.linalg.norm(axis), atol=1e-6), axis
        assert abs(np.abs(lead).max() - 12.0) < 1e-9


def test_angles_off_axis() -> None:
    axis = np.array([1.0, 0.0, 0.0])
    up, left = angles_off_axis(np.array([1.0, 0.0, 1.0]), axis)
    assert abs(up - 45.0) < 1e-6 and abs(left) < 1e-6
    up, left = angles_off_axis(np.array([1.0, 1.0, 0.0]), axis)
    assert abs(up) < 1e-6 and abs(left - 45.0) < 1e-6          # +y is to the left when looking along +x


def test_colours_and_words() -> None:
    assert push_colour(3.0, 4.0, 1.0) == GREEN
    assert push_colour(30.0, 0.0, 1.0) == RED
    assert push_colour(30.0, 0.0, MIN_PUSH / 2) == GREY
    assert push_colour(0.0, 0.0, 1.0, forward=False) == GREY
    lead, ideal = np.array([0, -1.5, -11.7, -7.4, 0.0]), np.array([0, -5.3, -12.0, -9.8, 0.0])
    assert readout_text(-25.0, 2.0, 1.0, lead, ideal, 1.1).startswith("# Off the port's line: 25° down, 2° left")
    assert readout_text(3.0, 2.0, 1.0, lead, ideal, 1.1).startswith("# Straight")
    assert readout_text(3.0, 2.0, 0.0, lead, ideal, 0.0).startswith("# No push yet")
    assert readout_text(3.0, 2.0, 1.0, lead, ideal, 0.3, forward=False).startswith("# Pulling back")


def test_scene_draws_a_tick(model: ArmModel, tmp: Path) -> None:
    import rerun as rr

    rr.init("push_view_test", spawn=False)
    rr.save(str(tmp / "push_view_test.rrd"))
    scene = PushScene(model, {"axis": [1.0, 0.0, 0.0], "seated_tip_m": [0.3, 0.0, 0.03]})
    scene.setup()
    cmd = POSE.copy()
    cmd[:5] += model.lead_for_push(POSE, np.array([1.0, 0.0, 0.0]))
    out = scene.update(0.0, POSE, cmd, np.zeros(6), np.full(6, 1100.0))
    assert out["forward"] and abs(out["up_deg"]) < 1e-4 and abs(out["left_deg"]) < 1e-4, out
    assert abs(out["elbow_a"] - 1.1) < 1e-6
    out = scene.update(0.05, POSE, POSE, np.zeros(6), np.zeros(6))      # no lead at all: nothing breaks
    assert out["strength"] == 0.0
    rr.disconnect()
    assert (tmp / "push_view_test.rrd").stat().st_size > 1_000_000       # the meshes went in


def test_fit_port_from_episodes(model: ArmModel, tmp: Path) -> None:
    """A made-up insertion: the gripper travels 20 mm along a known level line while the elbow pushes."""
    axis = np.array([0.96, -0.28, 0.0])
    lead = np.zeros(6)
    lead[:5] = np.degrees(np.linalg.lstsq(model.jacobian(POSE), 0.02 * axis, rcond=None)[0])
    states = np.array([POSE + lead * k for k in np.linspace(-1.0, 0.0, 40)], dtype=np.float32)
    currents = np.zeros((40, 6), dtype=np.float32)
    currents[10:, 2] = 900.0
    path = tmp / "ep_0001_y1.npz"
    np.savez(path, states=states, currents_ma=currents)
    cfg = fit_port(model, [path])
    assert np.allclose(cfg["axis"], axis / np.linalg.norm(axis), atol=0.02), cfg
    assert np.allclose(cfg["seated_tip_m"], model.tip(POSE), atol=1e-3), cfg


def test_publish_is_cheap_and_does_nothing_unstarted() -> None:
    view = PushView(config={"axis": [1.0, 0.0, 0.0], "seated_tip_m": None})
    q = np.zeros(6, dtype=np.float32)
    view.publish(q, q, q, q)                 # not started: returns without touching anything
    view.close()


def main() -> int:
    import tempfile

    model = ArmModel.load()
    model.offsets_deg = np.array([3.74, -4.26, -4.35, -3.43, 0.0])     # this rig's calibration on 28 Dec, fixed here
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        tests = [lambda: test_meshes_exist(model), lambda: test_jacobian_matches_small_moves(model),
                 lambda: test_grasp_point_is_in_front_and_low(model), lambda: test_lead_and_push_are_inverse(model),
                 test_angles_off_axis, test_colours_and_words, lambda: test_scene_draws_a_tick(model, tmp),
                 lambda: test_fit_port_from_episodes(model, tmp), test_publish_is_cheap_and_does_nothing_unstarted]
        t0 = time.perf_counter()
        for test in tests:
            test()
    print(f"push view: {len(tests)} tests passed in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
