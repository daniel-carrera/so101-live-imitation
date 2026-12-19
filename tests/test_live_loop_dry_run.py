#!/usr/bin/env python3
"""The whole live loop with a fake arm: two demonstrations, then the network drives, with one takeover.

SLOW (about 25 s; uses the GPU). It runs live_imitation/runtime.py unchanged, at the real 20 Hz, with the
arm, cameras, keyboard and microphone swapped for the stand-ins in tests/fake_rig.py. What it protects: a
change to the loop that only shows up once a session is under way (a mode that is never left, an episode
that is not saved, the network never being asked, a command larger than the clamp).

It cannot tell whether the arm moves well. Timing here is looser than on the rig: no servo bus, no cameras.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_imitation.runtime as runtime
from fake_rig import FakeCameras, FakeKeyboard, FakeMic, FakeRig, Script

# One list of keys per tick (20 ticks a second). n = start, SPACE = take over / hand back, w = success, q = quit.
SCRIPT = Script(
    keys={
        5: "n", 8: " ", 10: " ", 72: "w",          # episode 1: a 3 s demonstration
        76: "n", 79: " ", 81: " ", 143: "w",       # episode 2: a 3 s demonstration, after which the network trains
        230: "n",                                  # episode 3: the network drives ...
        300: " ", 320: " ",                        # ... the person takes over for a second ...
        342: " ", 380: "w",                        # ... hands back, and marks success
        385: "f",                                  # ignored: no episode is running
        390: "n", 420: "f",                        # episode 4: the network drives, marked as a failure
        425: "q",
    },
    driving=[(10, 72), (81, 143), (320, 342)],
)


def run() -> tuple[dict, FakeRig, Path]:
    rig = FakeRig(SCRIPT)
    patches = {
        "discover_macos_cameras": lambda: (["front", "wrist"], 0, 1),
        "DualCameraRig": lambda f, w, size=140: FakeCameras(rig),
        "SO101Rig": lambda cfg: rig,
        "MicVoiceTrigger": FakeMic,
        "RawKeyboard": lambda: FakeKeyboard(SCRIPT),
    }
    saved = {name: getattr(runtime, name) for name in patches}
    session_root = Path(tempfile.mkdtemp(prefix="dry_run_"))
    try:
        for name, fake in patches.items():
            setattr(runtime, name, fake)
        cfg = runtime.LiveSessionConfig(
            no_mic=True, show_view=False, purpose="dry run", layout_path=None, cam_warmup_s=0.0, sessions_root=session_root,
        )
        summary = runtime.run_live_session(cfg)
    finally:
        for name, real in saved.items():
            setattr(runtime, name, real)
    return summary, rig, Path(summary["session_dir"])


def check(summary: dict, rig: FakeRig, session: Path) -> None:
    eps = summary["episodes"]
    assert [e["episode_id"] for e in eps] == [1, 2, 3, 4], eps
    assert [e["outcome_y"] for e in eps] == [1, 1, 1, 0], eps
    print("ok  four episodes ended as scripted: success, success, success, fail")

    assert summary["trainer_error"] is None and not summary["archiver_errors"], (summary["trainer_error"], summary["archiver_errors"])
    assert summary["stats_locked"] is True and summary["grad_steps"] > 100, summary["grad_steps"]
    assert summary["success_episodes"] == 3 and summary["non_finite_skips"] == 0
    print(f"ok  the network trained ({summary['grad_steps']} steps, {summary['grad_steps_per_sec']:.0f}/s) on the 3 successes only")

    assert summary["inference_ms"]["queries"] >= 20, summary["inference_ms"]
    print(f"ok  the network was asked for {summary['inference_ms']['queries']} plans (median {summary['inference_ms']['median']} ms)")

    assert rig.biggest_jump <= 15.0 + 1e-3 and summary["max_step_cmd_deg"] <= 15.0 + 1e-3, rig.biggest_jump
    assert all(np.isfinite(c).all() for c in rig.sent)
    print(f"ok  no command further than the 15 deg clamp from the arm (largest {rig.biggest_jump:.2f} deg), none non-finite")

    files = sorted(p.name for p in session.glob("ep_*.npz"))
    assert files == ["ep_0001_y1.npz", "ep_0002_y1.npz", "ep_0003_y1.npz", "ep_0004_y0.npz"], files
    assert (session / "policy.pt").exists() and (session / "stats.json").exists() and (session / "session_summary.json").exists()
    print("ok  every episode, the checkpoint and the summary were saved")

    demo = np.load(session / "ep_0001_y1.npz")
    human = demo["human"]
    assert human[:3].sum() == 0 and human[-10:].all() and len(demo["plan_ticks"]) == 0, human
    live = np.load(session / "ep_0003_y1.npz")
    human = live["human"]
    assert human[:50].sum() == 0 and 15 <= human.sum() <= 30 and human[-20:].sum() == 0, int(human.sum())
    assert len(live["plan_ticks"]) >= 10 and live["plan_chunks"].shape[1:] == (8, 5, 6)
    assert len(live["states"]) == len(live["actions"]) == len(live["images"]) == len(human)
    print(f"ok  episode 3: network, then {int(human.sum())} ticks of the person, then the network again; {len(live['plan_ticks'])} plans logged")

    moved = float(np.abs(np.diff(live["actions"][:50, :5], axis=0)).sum())
    assert moved > 0.5, moved
    print(f"ok  the network's commands moved the arm ({moved:.1f} deg of travel in its first 2.5 s)")

    assert rig.shut_down and summary["arm_shutdown_state"] == "holding"
    work = summary["loop_work_ms"]
    assert work["median"] < 25.0, work
    print(f"ok  shut down holding the arm; loop work {work['median']} ms median, {work['max']} ms max, {work['misses_ge_50ms']} ticks over 50 ms")

    m = json.loads((session / "manifest.json").read_text())
    assert m["complete"] is True and m["git"]["commit"] and m["settings"]["lock_after_episodes"] == 2, m
    assert m["purpose"] == "dry run" and m["results"] == {"episodes": 4, "successes": 3, "grad_steps": summary["grad_steps"]}, m
    print(f"ok  manifest written and completed (code {m['git']['short']})")


if __name__ == "__main__":
    summary, rig, session = run()
    print("\n--- checks ---")
    check(summary, rig, session)
    shutil.rmtree(session.parent, ignore_errors=True)
    print("live loop dry run passed")
