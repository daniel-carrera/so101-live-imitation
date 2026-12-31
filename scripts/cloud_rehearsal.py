#!/usr/bin/env python3
"""Rehearse the whole cloud path on this Mac: learner process <- simulated internet <- the Mac-side client.

    python scripts/cloud_rehearsal.py                       # tiny network: proves the plumbing in about a minute
    python scripts/cloud_rehearsal.py --arch resnet34 --batch 8 --episodes 3    # the real network: real weight sizes

Everything runs on the CPU with 2 threads (never the Mac's GPU), reads recorded episodes without changing them, and
moves nothing. The learner is the same program that will run on the rented machine (scripts/cloud_learner.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from live_imitation.buffer import EpisodeData  # noqa: E402
from live_imitation.cloud.client import CloudTrainer, Link  # noqa: E402
from live_imitation.cloud.netsim import NetSim  # noqa: E402

SESSIONS = REPO / "results" / "sessions"


def load_episode(path: str) -> EpisodeData:
    z = np.load(path)
    return EpisodeData(episode_id=int(z["episode_id"]), images=z["images"], states=z["states"], actions=z["actions"],
                       human=z["human"], outcome_y=int(z["outcome_y"]), timestamps=z["timestamps"],
                       keep=z["keep"] if "keep" in z.files else None, learn=z["learn"] if "learn" in z.files else None)


def wait_for(cond, timeout_s: float, what: str) -> float:
    print(f"  waiting for {what} ...", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    while not cond():
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.02)
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", default="tiny", choices=["tiny", "resnet34"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--session", default="20261219_201803")
    ap.add_argument("--delay-ms", type=float, default=40.0, help="simulated one-way delay")
    ap.add_argument("--down-mbit", type=float, default=100.0)
    ap.add_argument("--up-mbit", type=float, default=20.0)
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--out", type=Path, default=None, help="write the numbers here as JSON")
    args = ap.parse_args()
    torch.set_num_threads(2)
    R: dict = {"arch": args.arch, "batch": args.batch, "simulated": {"delay_ms_one_way": args.delay_ms, "down_mbit": args.down_mbit, "up_mbit": args.up_mbit}}

    token = secrets.token_hex(16)                      # made up for this run, never written anywhere
    env = {**os.environ, "LI_CLOUD_TOKEN": token}
    out_dir = Path(os.environ.get("TMPDIR", "/tmp")) / f"cloud_rehearsal_{os.getpid()}"
    learner = subprocess.Popen([sys.executable, str(REPO / "scripts/cloud_learner.py"), "--arch", args.arch, "--batch", str(args.batch),
                                "--device", "cpu", "--threads", "2", "--capacity", "4000", "--port", str(args.port), "--out", str(out_dir)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    net = NetSim(listen_port=args.port + 1, target_port=args.port)       # starts as a perfect connection
    address = ("127.0.0.1", args.port + 1)                               # the ONE setting: tomorrow it is LI_CLOUD
    try:
        probe = Link(address, token, timeout_s=5.0)
        wait_for(lambda: _reachable(probe), 60.0, "the learner to start")

        # 0. A wrong token is turned away.
        try:
            Link(address, "wrong-token", timeout_s=3.0).call({"op": "status"})
            R["wrong_token_refused"] = False
        except ConnectionError:
            R["wrong_token_refused"] = True

        # 1. Round trip of a small request on a perfect local connection.
        rt = []
        for _ in range(30):
            t0 = time.perf_counter(); probe.call({"op": "status"}); rt.append((time.perf_counter() - t0) * 1000)
        R["status_round_trip_ms_localhost"] = round(statistics.median(rt), 2)

        # 2. Upload recorded episodes, let the learner train, fetch weights, plan with them.
        files = sorted(glob.glob(str(SESSIONS / args.session / "ep_*_y1.npz")))[: args.episodes]
        eps = [load_episode(f) for f in files]
        trainer = CloudTrainer(torch.device("cpu"), address=address, token=token, arch=args.arch, learn_rule="approved", session=args.session)
        pair, joints = eps[0].images[0], eps[0].states[0].astype(np.float32)
        before, ms0, _ = trainer.query_policy(pair, joints)
        trainer.start()
        uploads = []
        for ep in eps[:2]:
            trainer.submit_episode(ep)
            n = trainer.episodes_confirmed
            wait_for(lambda: trainer.episodes_confirmed > n, 60.0, "an upload")
            uploads.append({"episode": ep.episode_id, "ticks": len(ep.human), "megabytes": round(trainer.last_upload_mb, 1), "seconds": round(trainer.last_upload_s, 3)})
        R["uploads_localhost"] = uploads
        R["first_weights_after_s"] = round(wait_for(lambda: trainer.weights_version >= 0 and trainer.stats_locked, 300.0, "the first weights"), 2)
        R["weights_megabytes"] = round(trainer.last_fetch_mb, 2)
        R["weights_fetch_s_localhost"] = round(trainer.last_fetch_s, 3)
        R["weights_install_ms"] = round(trainer.last_install_ms, 1)
        after, ms1, lag = trainer.query_policy(pair, joints)
        R["plan_ok"] = bool(after.shape == (8, 5, 6) and np.isfinite(after).all())
        R["plan_changed_with_new_weights"] = bool(np.abs(after - before).max() > 1e-3)
        plan_ms = [trainer.query_policy(pair, joints)[1] for _ in range(10)]
        R["plan_ms_cpu_2_threads"] = round(statistics.median(plan_ms), 1)
        v0 = trainer.weights_version
        wait_for(lambda: trainer.weights_version > v0, 300.0, "newer weights")
        R["weights_keep_arriving"] = True

        # 3. The same over a slow, delayed connection.
        net.delay_s, net.down_mbit, net.up_mbit = args.delay_ms / 1000.0, args.down_mbit, args.up_mbit
        net.cut()                                        # connections reopen through the slow path
        slow = Link(address, token, timeout_s=10.0); rt = []
        for _ in range(10):
            t0 = time.perf_counter(); slow.call({"op": "status"}); rt.append((time.perf_counter() - t0) * 1000)
        R["status_round_trip_ms_simulated"] = round(statistics.median(rt), 1)
        v0 = trainer.weights_version
        wait_for(lambda: trainer.weights_version > v0 + 1, 600.0, "weights over the slow connection")
        R["weights_fetch_s_simulated"] = round(trainer.last_fetch_s, 2)
        if len(eps) > 2:
            n = trainer.episodes_confirmed
            trainer.submit_episode(eps[2])
            wait_for(lambda: trainer.episodes_confirmed > n, 600.0, "an upload over the slow connection")
            R["upload_simulated"] = {"megabytes": round(trainer.last_upload_mb, 1), "seconds": round(trainer.last_upload_s, 2)}
        ages = []
        for _ in range(40):                              # what the live loop would see: a plan every 200 ms
            ages.append(trainer.query_policy(pair, joints)[2] / 1000.0); time.sleep(0.2)
        R["weights_age_s_while_connected"] = {"median": round(statistics.median(ages), 2), "max": round(max(ages), 2)}

        # 4. The connection is cut in the middle of an upload.
        if len(eps) > 3:
            n, fails = trainer.episodes_confirmed, trainer.upload_failures + trainer._up_link.reopened
            frames_before = probe.call({"op": "status"})[0]["state"]["success_episodes"]
            trainer.submit_episode(eps[3])
            time.sleep(0.4); net.cut()
            wait_for(lambda: trainer.episodes_confirmed > n, 600.0, "the re-sent upload")
            time.sleep(1.0)
            state = probe.call({"op": "status"})[0]["state"]
            R["cut_mid_upload"] = {"failed_attempts": trainer.upload_failures + trainer._up_link.reopened - fails, "confirmed_after_retry": True,
                                   "episodes_on_learner_grew_by": state["success_episodes"] - frames_before}

        # 5. The instance is unreachable for 6 seconds, then comes back.
        v_down, fails = trainer.weights_version, trainer.fetch_failures
        net.down = True; net.cut()
        t0, plans_ok, ages = time.perf_counter(), 0, []
        while time.perf_counter() - t0 < 6.0:
            c, _, lag = trainer.query_policy(pair, joints)
            plans_ok += int(np.isfinite(c).all()); ages.append(lag / 1000.0); time.sleep(0.2)
        R["outage_6s"] = {"plans_made": plans_ok, "all_plans_ok": plans_ok == len(ages), "weights_version_frozen": trainer.weights_version == v_down,
                          "link_ok_flag": trainer.link_ok, "weights_age_s_at_end": round(ages[-1], 1), "failed_weight_requests": trainer.fetch_failures - fails}
        net.down = False
        R["outage_6s"]["recovered_after_s"] = round(wait_for(lambda: trainer.weights_version > v_down and trainer.link_ok, 120.0, "recovery"), 1)

        final = probe.call({"op": "status"})[0]["state"]
        R["learner_at_end"] = {k: final[k] for k in ("grad_steps", "version", "frames", "success_episodes", "loss_ema", "error")}
        R["learner_steps_per_s_cpu"] = round(final["steps_per_sec"], 2)
        trainer.stop()
        saved = probe.call({"op": "shutdown"})[0]["saved"]
        R["learner_saved_checkpoint"] = bool(saved and Path(saved).exists())
        R["bytes_through_relay"] = {"up_megabytes": round(net.bytes_up / 1e6, 1), "down_megabytes": round(net.bytes_down / 1e6, 1)}
    finally:
        net.close()
        learner.terminate()
        log = learner.communicate(timeout=20)[0]
    print(json.dumps(R, indent=2))
    print("\n--- learner log (last lines) ---\n" + "\n".join(log.strip().splitlines()[-6:]))
    if args.out:
        args.out.write_text(json.dumps(R, indent=2) + "\n")


def _reachable(link: Link) -> bool:
    try:
        link.call({"op": "status"})
        return True
    except ConnectionError:
        time.sleep(0.3)
        return False


if __name__ == "__main__":
    main()
