#!/usr/bin/env python3
"""Offline first: train the paper's network on a recorded session and score it on episodes it never saw.

    python scripts/cloud_offline_test.py --session sessions/20261219_160803          # on the rented GPU
    python scripts/cloud_offline_test.py --session ... --arch tiny --steps 200 --batch 32 --device cpu   # a quick check

Same data split and the same score as the frozen-head test (archive/side_quests/10_frozen_head): the ticks the
live session learned from, episodes 5, 10, 15 and 20 held out, and the error in degrees between the network's
plan and what was actually driven. The DINOv2 network scored 1.50 deg (arm) and 1.84 (gripper) there; doing
nothing scored 2.60.

It also reports the training speed in examples per second, to compare with the paper's 6,800-7,700.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_imitation.buffer import APPROVED, extract_human_chunks, training_ticks  # noqa: E402
from live_imitation.model import CURVE_DIM  # noqa: E402
from live_imitation.resnet_policy import make_policy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True, help="folder with the session's ep_*.npz files")
    ap.add_argument("--arch", default="resnet34", choices=["resnet34", "tiny", "paper34", "paper_tiny"])
    ap.add_argument("--batch", type=int, default=960)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--held", type=int, nargs="*", default=[5, 10, 15, 20])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-jitter", action="store_true", help="switch the colour jitter off (to see what it is worth)")
    ap.add_argument("--out", type=Path, default=Path("cloud_offline_test.json"))
    ap.add_argument("--lock-first", type=int, default=2, help="training episodes that set the scaling (0 = all of them; the paper uses 10)")
    ap.add_argument("--save", type=Path, default=None, help="folder to save the network into at every check, as step_N/policy.pt + stats.json "
                                                             "(a folder `run_live.py --eval FOLDER --vision resnet34` can load)")
    args = ap.parse_args()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    amp = dev.type == "cuda" and not args.arch.startswith("paper")   # the paper's policy trains in full precision
    if amp:
        torch.backends.cudnn.benchmark = True
    NOISE_DIM = 30 if args.arch.startswith("paper") else CURVE_DIM
    checks = sorted({s for s in (args.steps // 8, args.steps // 4, args.steps // 2, args.steps) if s > 0})

    # The ticks the live session learned from, cut into 5-slot chunks exactly as the buffer cuts them.
    D = {}
    for f in sorted(glob.glob(str(args.session / "ep_*.npz"))):
        z = np.load(f)
        learn = training_ticks(z["human"], z["keep"] if "keep" in z.files else None, int(z["outcome_y"]), APPROVED,
                               z["learn"] if "learn" in z.files else None)
        idx, q, c, m = extract_human_chunks(z["states"], z["actions"], learn)
        if len(idx):
            D[int(z["episode_id"])] = tuple(torch.from_numpy(a).to(dev) for a in (z["images"][idx], q, c, m))
    if not D:
        sys.exit(f"no episodes with ticks to learn from in {args.session}")
    train = [i for i in D if i not in args.held]
    held = [i for i in args.held if i in D]
    F, Q, C, M = (torch.cat([D[i][j] for i in train]) for j in range(4))
    first = sorted(train)[:args.lock_first] if args.lock_first > 0 else sorted(train)
    q2, c2, m2 = (torch.cat([D[i][j] for i in first]).float().cpu().numpy() for j in (1, 2, 3))
    print(f"{len(F)} training ticks from {len(train)} episodes; held out {held} ({sum(len(D[i][0]) for i in held)} ticks); device {dev}", flush=True)

    def evaluate(pol) -> dict:
        pol.eval()
        torch.manual_seed(1)
        noise = torch.randn(11, 8, NOISE_DIM, device=dev)
        arm, grip, stay = [], [], []
        for i in held:
            Fi, Qi, Ci, Mi = D[i]
            for k in (Mi.sum(1) == 5).nonzero()[:, 0].tolist()[::2]:
                pred = pol.predict_chunks(Fi[k:k + 1], Qi[k:k + 1], noise).float().mean(0)
                err = (pred - Ci[k]).abs()
                arm.append(err[:, :5].mean().item()); grip.append(err[:, 5].mean().item())
                stay.append((Qi[k][None, :5] - Ci[k][:, :5]).abs().mean().item())
        pol.train()
        if not arm:                                          # nothing held out: this run only trains and saves
            return {"arm_deg": float("nan"), "gripper": float("nan"), "doing_nothing_deg": float("nan"), "plans": 0}
        return {"arm_deg": float(np.mean(arm)), "gripper": float(np.mean(grip)), "doing_nothing_deg": float(np.mean(stay)), "plans": len(arm)}

    results = {"session": str(args.session), "arch": args.arch, "batch": args.batch, "device": str(dev), "runs": {}}
    for seed in args.seeds:
        torch.manual_seed(seed)
        pol = make_policy(args.arch).to(dev)
        if args.no_jitter:
            pol.spatial_head.jitter = {k: 0.0 for k in pol.spatial_head.jitter}
        pol.lock_normalization(q2, c2, m2)
        opt = torch.optim.Adam(pol.spatial_head.parameters(), lr=3e-4)
        opt_planner = torch.optim.AdamW(pol.denoiser.parameters(), lr=3e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        losses, t0 = [], time.perf_counter()
        for step in range(1, args.steps + 1):
            ix = torch.randint(0, len(F), (args.batch,), device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = pol.ddpm_loss(F[ix], Q[ix], C[ix], M[ix])
            opt.zero_grad(set_to_none=True); opt_planner.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.step(opt_planner); scaler.update()
            if step % 20 == 0:
                losses.append(float(loss.detach()))
            if step in checks:
                if amp:
                    torch.cuda.synchronize()
                took = time.perf_counter() - t0
                t_eval = time.perf_counter()
                r = {**evaluate(pol), "loss": float(np.mean(losses[-25:])) if losses else float(loss.detach()), "seconds": round(took, 1),
                     "examples_per_s": round(step * args.batch / took)}
                t0 += time.perf_counter() - t_eval          # the checks are not counted in the training speed
                results["runs"][f"seed{seed}_step{step}"] = r
                print(f"seed {seed} step {step:6d}: loss {r['loss']:.4f} | held-out error: arm {r['arm_deg']:.2f} deg, gripper {r['gripper']:.2f} "
                      f"(doing nothing {r['doing_nothing_deg']:.2f}; {r['plans']} plans) | {r['examples_per_s']} examples/s", flush=True)
                args.out.write_text(json.dumps(results, indent=1) + "\n")
                if args.save is not None:
                    d = args.save / f"seed{seed}_step{step}"
                    d.mkdir(parents=True, exist_ok=True)
                    torch.save({"model_state_dict": pol.state_dict(), "arch": args.arch, "grad_steps": step, "weights_version": step // 5,
                                "stats_locked": True, "batch_size": args.batch, "lr": 3e-4}, d / "policy.pt")
                    stats = {"stats_locked": True, **{k: getattr(pol, k).cpu().tolist() for k in ("q_mean", "q_std", "a_mean", "a_std", "c_mean", "c_std")}}
                    (d / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
