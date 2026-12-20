#!/usr/bin/env python3
"""The whole live loop with a fake arm and --vision resnet34: this machine plans, a learner on localhost trains.
Then an evaluation of the saved network with no learner at all.

SLOW (about a minute; CPU only, the GPU is not used). It runs live_imitation/runtime.py as it is, with the arm,
cameras and keyboard swapped for tests/fake_rig.py, the network swapped for a tiny one, and the rented GPU swapped
for a learner thread in this process. What it protects: the live loop's calls on the cloud trainer (episodes go up,
weights come down mid-session, the network drives, snapshots and the final network are saved and reload).
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live_imitation.runtime as runtime
from fake_rig import FakeViewer
from live_imitation.cloud.client import CloudTrainer
from live_imitation.cloud.learner import CloudLearner, serve
from test_live_loop_dry_run import EVAL_LAYOUT, EVAL_SCRIPT, SCRIPT, run

torch.set_num_threads(2)
CPU = torch.device("cpu")


def main() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ["LI_CLOUD_TOKEN"] = "dry-run-token-not-a-secret"
    learner = CloudLearner(CPU, arch="tiny", batch_size=16, capacity=2000)
    learner.start()
    server = serve(learner, os.environ["LI_CLOUD_TOKEN"], port=port)
    made: list[CloudTrainer] = []

    def tiny_on_cpu(**kw) -> CloudTrainer:        # the loop asks for a ResNet-34 on the GPU; the test gives it a tiny one on the CPU
        made.append(CloudTrainer(**{**kw, "device": CPU, "arch": "tiny"}))
        return made[-1]

    real = runtime.CloudTrainer
    runtime.CloudTrainer = tiny_on_cpu
    try:
        summary, rig, session = run(SCRIPT, vision="resnet34", cloud=f"127.0.0.1:{port}", snapshot_every=1)
        print("\n--- checks ---")
        mac = made[0]
        assert [e["outcome_y"] for e in summary["episodes"]] == [1, 1, 1, 0] and summary["trainer_error"] is None
        assert learner.buffer.success_episodes == 3 and mac.episodes_confirmed == 3 and learner.error is None
        expected = sum(int(np.load(f)["human"].sum()) for f in sorted(session.glob("ep_*_y1.npz")))
        assert learner.buffer.size == expected, (learner.buffer.size, expected)
        print(f"ok  the three successful episodes reached the learner ({expected} ticks of the person's driving); the failed one sent nothing")

        assert summary["stats_locked"] and summary["grad_steps"] > 20 and mac.weights_version > 2 and mac.fetch_failures == 0
        print(f"ok  the learner trained ({learner.grad_steps} steps) and this side took {mac.weights_version} sets of weights during the session")

        live = np.load(session / "ep_0003_y1.npz")
        assert summary["inference_ms"]["queries"] >= 20 and len(live["plan_ticks"]) >= 10
        assert rig.biggest_jump <= 15.0 + 1e-3 and all(np.isfinite(c).all() for c in rig.sent)
        moved = float(np.abs(np.diff(live["actions"][:50, :5], axis=0)).sum())
        assert moved > 0.5, moved
        lag = summary.get("policy_lag_ms") or {}
        print(f"ok  the network drove episode 3 from here ({summary['inference_ms']['queries']} plans, median {summary['inference_ms']['median']} ms on the CPU); "
              f"no command past the clamp; weights age {lag.get('median', 'n/a')} ms median")

        final = torch.load(session / "policy.pt", map_location="cpu", weights_only=True)
        early = torch.load(session / "snapshots" / "ep_0003" / "policy.pt", map_location="cpu", weights_only=True)
        assert final["arch"] == "tiny" and final["stats_locked"] and 0 < early["grad_steps"] <= final["grad_steps"]
        assert (session / "stats.json").exists() and (session / "session_summary.json").exists()
        m = json.loads((session / "manifest.json").read_text())
        assert m["complete"] and m["settings"]["vision"] == "resnet34" and m["settings"]["cloud"] == f"127.0.0.1:{port}"
        assert any("AUTO [LIVE POLICY]" in b for b in FakeViewer.banners)
        print("ok  snapshots, the final network and the manifest (vision and learner address) were saved")

        # Evaluation needs no learner: stop it, then test the saved network.
        server.shutdown(); server.server_close(); learner.stop()
        FakeViewer.banners.clear()
        layout_path = session.parent / "two_spots.json"
        layout_path.write_text(json.dumps(EVAL_LAYOUT))
        ev, ev_rig, ev_session = run(EVAL_SCRIPT, vision="resnet34", eval_from=session, layout_path=layout_path,
                                     tries_per_spot=2, time_limit_s=2.0, purpose="dry run eval")
        tries = [json.loads(line) for line in (ev_session / "eval_tries.jsonl").read_text().splitlines()]
        assert [t["ended_by"] for t in tries] == ["time_limit", "key_w", "stopped", "key_f"], tries
        after = torch.load(ev_session / "policy.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(final["model_state_dict"][k], after["model_state_dict"][k]) for k in final["model_state_dict"])
        assert made[1].address is None and ev["inference_ms"]["queries"] >= 15 and ev["trainer_error"] is None
        print(f"ok  evaluation with the learner switched off: four tries, {ev['inference_ms']['queries']} plans, the network unchanged")
        shutil.rmtree(session.parent, ignore_errors=True)
        shutil.rmtree(ev_session.parent, ignore_errors=True)
    finally:
        runtime.CloudTrainer = real
        try:
            server.shutdown(); server.server_close()
        except Exception:
            pass
    print("cloud live loop dry run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
