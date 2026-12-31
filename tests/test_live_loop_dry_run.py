#!/usr/bin/env python3
"""The whole live loop with a fake arm: two demonstrations, then the network drives, with one takeover.
Then an evaluation of the network that session saved: four tries with no help, nothing learned.

SLOW (about 50 s; uses the GPU). It runs live_imitation/runtime.py unchanged, at the real 20 Hz, with the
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_imitation.runtime as runtime
from fake_rig import START_Q, FakeCameras, FakeKeyboard, FakeMic, FakeReviewWindow, FakeRig, FakeViewer, Script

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


# The 'approved' rule: 'k' keeps the network's driving for training; good parts of a failed episode still count.
KEEP_SCRIPT = Script(
    keys={
        5: "n", 8: " ", 10: " ", 72: "w",          # episodes 1 and 2: demonstrations, as above
        76: "n", 79: " ", 81: " ", 143: "w",
        230: "n", 250: "k", 290: "k",              # episode 3: kept for 2 s, tapped off (last 0.5 s dropped) ...
        300: "k", 330: " ", 350: " ",              # ... kept again until a takeover (last 0.5 s dropped) ...
        372: " ", 380: "k", 400: "w",              # ... handed back, kept to the end, success
        402: "n",                                  # refused: episode 3 is still in the review window
        410: "n", 420: "k", 440: "k",              # episode 4: a kept stretch that was tapped off ...
        450: "k", 470: "f",                        # ... and one still going when the episode failed
        475: "q",
    },
    driving=[(10, 72), (81, 143), (350, 372)],
)


def check_keep(summary: dict, rig: FakeRig, session: Path) -> None:
    from live_imitation.buffer import APPROVED, training_ticks

    assert [e["outcome_y"] for e in summary["episodes"]] == [1, 1, 1, 0] and summary["trainer_error"] is None
    ep3, ep4 = np.load(session / "ep_0003_y1.npz"), np.load(session / "ep_0004_y0.npz")
    k3, h3, k4 = ep3["keep"], ep3["human"], ep4["keep"]

    def runs(flags):   # (start, length) of each stretch of ones
        edges = np.flatnonzero(np.diff(np.concatenate([[0], flags, [0]])))
        return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]

    assert not (k3 & h3).any() and np.load(session / "ep_0001_y1.npz")["keep"].sum() == 0
    r3 = runs(k3)
    assert len(r3) == 3 and 28 <= r3[0][1] <= 31 and 18 <= r3[1][1] <= 21 and r3[2][0] + r3[2][1] == len(k3), r3
    print(f"ok  episode 3 kept three stretches of the network's driving ({[n for _, n in r3]} ticks): each tap-off and the takeover dropped the last half second")

    r4 = runs(k4)
    assert len(r4) == 2 and 8 <= r4[0][1] <= 11 and r4[1][0] + r4[1][1] == len(k4), r4
    learned = training_ticks(ep4["human"], k4, 0, APPROVED)
    assert runs(learned) == [r4[0]], runs(learned)
    print(f"ok  episode 4 failed: its tapped-off stretch ({r4[0][1]} ticks) is learned from, the one that ran into the failure is not")

    # The review (a stand-in here) opened with those marks and added the first five network-driven ticks of each episode.
    assert FakeReviewWindow.reviewed == [3, 4] and "learn" not in np.load(session / "ep_0001_y1.npz").files
    for z, y in ((ep3, 1), (ep4, 0)):
        opened = training_ticks(z["human"], z["keep"], y, APPROVED)
        extra = np.zeros_like(opened)
        extra[np.flatnonzero(z["human"] == 0)[:5]] = 1
        assert (z["learn"] == (opened | extra)).all() and float(z["review_s"]) == 4.0
    assert 58 <= len(k4) <= 62, len(k4)          # episode 4 began at the second 'n': the first was refused mid-review
    assert summary["episodes"][2]["review_s"] == 4.0 and summary["episodes"][2]["learn_steps"] == int(ep3["learn"].sum())
    print("ok  episodes 3 and 4 waited for the review, 'n' was refused meanwhile, and the review's marks were saved with them")

    assert summary["success_episodes"] == 4      # here: episodes that added training ticks, the failed one included
    expected = sum(int(training_ticks(z["human"], z["keep"], int(z["outcome_y"]), APPROVED, z["learn"] if "learn" in z.files else None).sum())
                   for z in (np.load(f) for f in sorted(session.glob("ep_*.npz"))))
    assert summary["buffer_frames_D_H"] == expected, (summary["buffer_frames_D_H"], expected)
    assert summary["episodes"][2]["kept_steps"] == int(k3.sum())
    print(f"ok  the training buffer holds exactly the reviewed marks ({expected} ticks)")

    shown = FakeViewer.banners
    assert any("KEEPING the network's driving" in b for b in shown) and any(b.endswith("'k'=KEEP") for b in shown)
    assert rig.biggest_jump <= 15.0 + 1e-3 and json.loads((session / "manifest.json").read_text())["settings"]["learn_rule"] == "approved"
    print("ok  the camera window showed KEEPING while it was on; the manifest records the rule")


# Evaluation of the session above: two spots, two tries each, 2 s per try.
EVAL_SCRIPT = Script(
    keys={
        5: "n",                # try 1 runs into the 2 s time limit at tick 45, then the arm glides home
        47: "n",               # refused: the try is still being judged
        130: "n", 150: "w",    # try 2: the person says success
        260: "n", 275: " ",    # try 3: the person stops it; the arm holds
        300: "g",              # ... and is sent home by hand
        390: "n", 410: "f",    # try 4: the person says failure
        520: "n",              # refused: all tries are done
        525: "q",
    },
)
EVAL_LAYOUT = {
    "name": "dry_run_two_spots", "object": "orange", "object_size_mm": 30, "tolerance_mm": 5,
    "goals": [{"name": "tray", "centre_mm": [187.4, 106.6], "size_mm": [72, 80]}],
    "task": {"success": "object_in_goal", "goal": "tray"},
    "spots": [{"name": "A2", "centre_mm": [25, 75], "role": "practice"}, {"name": "A1", "centre_mm": [25, 25], "role": "test"}],
}


def run(script: Script = SCRIPT, **settings) -> tuple[dict, FakeRig, Path]:
    rig = FakeRig(script)
    patches = {
        "discover_macos_cameras": lambda: (["front", "wrist"], 0, 1),
        "DualCameraRig": lambda f, w, size=140: FakeCameras(rig),
        "SO101Rig": lambda cfg: rig,
        "MicVoiceTrigger": FakeMic,
        "RawKeyboard": lambda: FakeKeyboard(script),
        "NetViewDisplay": FakeViewer,
        "ReviewWindow": FakeReviewWindow,
    }
    saved = {name: getattr(runtime, name) for name in patches}
    session_root = Path(tempfile.mkdtemp(prefix="dry_run_"))
    try:
        for name, fake in patches.items():
            setattr(runtime, name, fake)
        cfg = runtime.LiveSessionConfig(**{
            "no_mic": True, "show_view": True, "purpose": "dry run", "layout_path": None, "cam_warmup_s": 0.0,
            "sessions_root": session_root, **settings,
        })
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

    snaps = sorted(d.name for d in (session / "snapshots").iterdir())
    assert snaps == ["ep_0003", "ep_0004"], snaps        # a snapshot per episode here, but none before the network exists
    early = torch.load(session / "snapshots" / "ep_0003" / "policy.pt", map_location="cpu")
    final = torch.load(session / "policy.pt", map_location="cpu")
    assert 0 < early["grad_steps"] < final["grad_steps"] and early["stats_locked"], (early["grad_steps"], final["grad_steps"])
    assert (session / "snapshots" / "ep_0003" / "stats.json").exists()
    print(f"ok  snapshots saved after episodes 3 and 4 ({early['grad_steps']} steps, then more), none before training began")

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

    assert rig.shut_down and summary["arm_shutdown_state"] == "torque-off"
    work = summary["loop_work_ms"]
    assert work["median"] < 25.0, work
    shown = FakeViewer.banners
    assert any("HUMAN [h=1] RECORDING" in b for b in shown) and any("AUTO [LIVE POLICY]" in b for b in shown), shown[:5]
    assert any(b.startswith("STANDBY (after Ep 4)") for b in shown)
    print(f"ok  the camera window was told each mode ({len(shown)} different banners)")

    print(f"ok  shut down holding the arm; loop work {work['median']} ms median, {work['max']} ms max, {work['misses_ge_50ms']} ticks over 50 ms")

    m = json.loads((session / "manifest.json").read_text())
    assert m["complete"] is True and m["git"]["commit"] and m["settings"]["lock_after_episodes"] == 2, m
    assert m["purpose"] == "dry run" and m["results"] == {"episodes": 4, "successes": 3, "grad_steps": summary["grad_steps"]}, m
    print(f"ok  manifest written and completed (code {m['git']['short']})")


def check_evaluation(summary: dict, rig: FakeRig, session: Path, evaluated: Path) -> None:
    tries = [json.loads(line) for line in (session / "eval_tries.jsonl").read_text().splitlines()]
    assert [t["ended_by"] for t in tries] == ["time_limit", "key_w", "stopped", "key_f"], tries
    assert [t["index"] for t in tries] == [1, 2, 3, 4] and len(summary["episodes"]) == 4
    assert sorted(t["spot"] for t in tries) == ["A1", "A1", "A2", "A2"]
    print("ok  four tries ended as scripted (time limit, 'w', stopped, 'f'); the two early 'n' presses were refused")

    assert 1.95 <= tries[0]["seconds"] <= 2.05, tries[0]["seconds"]
    print(f"ok  the time limit ended try 1 after {tries[0]['seconds']} s")

    # The fake camera shows no table tags, so the table cannot be measured and the person's key decides.
    assert all(t["verdict"]["where"] == "not_judged" and t["verdict"]["success"] is None for t in tries)
    assert [t["success"] for t in tries] == [False, True, False, False], [t["success"] for t in tries]
    assert summary["evaluation"]["all"] == {"successes": 1, "tries": 4, "rate": 0.25, "low": 0.046, "high": 0.699}, summary["evaluation"]["all"]
    print("ok  with the table not measurable, only the try marked 'w' counts: 1 of 4 (plausible range 5% to 70%)")

    loaded = torch.load(evaluated / "policy.pt", map_location="cpu")
    before, after = loaded["model_state_dict"], torch.load(session / "policy.pt", map_location="cpu")["model_state_dict"]
    assert all(torch.equal(before[k], after[k]) for k in before) and summary["grad_steps"] == loaded["grad_steps"]
    assert not (session / "snapshots").exists()          # an evaluation saves no snapshots of its own
    assert summary["buffer_frames_D_H"] == 0 and summary["success_episodes"] == 0 and summary["trainer_error"] is None
    print(f"ok  nothing was learned: the network is identical to the one loaded ({summary['grad_steps']} steps)")

    assert summary["inference_ms"]["queries"] >= 15 and rig.biggest_jump <= 15.0 + 1e-3
    assert all(np.load(f)["human"].sum() == 0 for f in session.glob("ep_*.npz"))
    print(f"ok  the network drove every try ({summary['inference_ms']['queries']} plans), with no tick of human control")

    counts = [b.split(" s LEFT")[0].strip() for b in FakeViewer.banners if " s LEFT | EVALUATION try 1 of 4" in b]
    assert counts == ["2", "1"], counts
    assert not any("LIVE POLICY" in b or "takeover" in b for b in FakeViewer.banners)
    print("ok  the camera window counted the try down: 2 s left, then 1 s left")

    off_home = float(np.max(np.abs(rig.follower - START_Q)))
    assert off_home < 2.0, off_home   # the fake servo trails its last goal by a little; the real one settles on it
    print(f"ok  the arm glided home by itself after the last try ({off_home:.2f} deg from Home)")

    m = json.loads((session / "manifest.json").read_text())
    assert m["complete"] and m["results"]["evaluation_of"] == f"{evaluated.parent.parent.name}/ep_0003", m["results"]
    assert m["results"]["tries"] == 4
    assert m["layout"]["name"] == "dry_run_two_spots" and (session / "layout.json").exists()
    print("ok  manifest names the session that was evaluated and keeps the layout")


if __name__ == "__main__":
    summary, rig, session = run(snapshot_every=1)
    print("\n--- checks ---")
    check(summary, rig, session)
    print("live loop dry run passed\n")
    assert not any("KEEP" in b for b in FakeViewer.banners)      # the baseline rule shows no 'k' key
    FakeViewer.banners.clear()
    k_summary, k_rig, k_session = run(KEEP_SCRIPT, learn_rule="approved", review=True, snapshot_every=0)
    print("\n--- checks: learning from approved driving ---")
    check_keep(k_summary, k_rig, k_session)
    shutil.rmtree(k_session.parent, ignore_errors=True)
    print("keep-key dry run passed\n")

    layout_path = session.parent / "two_spots.json"
    layout_path.write_text(json.dumps(EVAL_LAYOUT))
    snapshot = session / "snapshots" / "ep_0003"       # evaluate the network as it was mid-session, not the final one
    eval_summary, eval_rig, eval_session = run(
        EVAL_SCRIPT, eval_from=snapshot, snapshot_every=1, layout_path=layout_path, tries_per_spot=2, time_limit_s=2.0, purpose="dry run eval",
    )
    print("\n--- evaluation checks ---")
    check_evaluation(eval_summary, eval_rig, eval_session, snapshot)
    shutil.rmtree(session.parent, ignore_errors=True)
    shutil.rmtree(eval_session.parent, ignore_errors=True)
    print("evaluation dry run passed")
