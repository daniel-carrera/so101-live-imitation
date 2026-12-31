"""Train a session's own DINOv2 network further on that session's episodes, on this Mac, with no arm.

    python scripts/dinov2_offline_train.py --session results/sessions/20261220_141116 --steps 45000 --save cloud_runs/dinov2_141116

For comparing against a cloud-trained network on equal terms: it starts from the session's saved network (and its
scaling), uses the live trainer's own step (batch 256, Adam 3e-4, the same gradient clip) on the same ticks the
session learned from, and saves folders that `run_live.py --eval FOLDER` loads.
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from live_imitation.buffer import HUMAN_SUCCESS, extract_human_chunks, training_ticks  # noqa: E402
from live_imitation.model import FrozenDINOv2Small, LivePolicy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=45000, help="total training steps to reach, counting the session's own")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--clip", type=float, default=10.0, help="gradient clip, as the live trainer")
    ap.add_argument("--rule", default=HUMAN_SUCCESS)
    ap.add_argument("--save", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    dev = torch.device(args.device)

    enc = FrozenDINOv2Small(img_size=140).to(dev).eval()
    P, Q, C, M = [], [], [], []
    for f in sorted(glob.glob(str(args.session / "ep_*.npz"))):
        z = np.load(f)
        learn = training_ticks(z["human"], z["keep"] if "keep" in z.files else None, int(z["outcome_y"]), args.rule,
                               z["learn"] if "learn" in z.files else None)
        idx, q, c, m = extract_human_chunks(z["states"], z["actions"], learn)
        if not len(idx):
            continue
        imgs = z["images"][idx]
        for a in range(0, len(imgs), 64):
            with torch.inference_mode():
                v = torch.from_numpy(imgs[a:a + 64].reshape(-1, 140, 140, 3)).to(dev)
                P.append(enc.encode_views(v).half().reshape(-1, 2, 384, 10, 10))
        Q.append(torch.from_numpy(q).to(dev)); C.append(torch.from_numpy(c).to(dev)); M.append(torch.from_numpy(m).to(dev))
    P, Q, C, M = (torch.cat(x) for x in (P, Q, C, M))
    P = P.clone()   # out of inference mode, so it can be indexed into training batches

    ckpt = torch.load(args.session / "policy.pt", map_location=dev)
    pol = LivePolicy(grid_size=10).to(dev)
    pol.load_state_dict(ckpt["model_state_dict"], strict=True)
    assert bool(pol.stats_locked.item()), "the session's network has no scaling yet"
    lr, scale = float(ckpt.get("lr", 3e-4)), float(ckpt.get("head_lr_scale", 1.0))
    opt = torch.optim.Adam([{"params": list(pol.spatial_head.parameters()), "lr": lr * scale},
                            {"params": list(pol.denoiser.parameters()), "lr": lr}])
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    step = int(ckpt["grad_steps"])
    checks = sorted({s for s in (args.steps // 4, args.steps // 2, args.steps) if s > step})
    print(f"{len(P)} ticks; starting at step {step}, going to {args.steps}; batch {args.batch}; device {dev}", flush=True)

    ema, t0 = None, time.perf_counter()
    while step < args.steps:
        ix = torch.randint(0, len(P), (args.batch,), device=dev)
        opt.zero_grad(set_to_none=True)
        loss = pol.ddpm_loss(P[ix], Q[ix], C[ix], M[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), args.clip)
        opt.step()
        step += 1
        if step % 50 == 0:
            v = float(loss.item()); ema = v if ema is None else 0.95 * ema + 0.05 * v
        if step in checks:
            d = args.save / f"step{step}"
            d.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": pol.state_dict(), "optimizer_state_dict": opt.state_dict(), "grad_steps": step,
                        "weights_version": step // 5, "stats_locked": True, "batch_size": args.batch, "lr": lr,
                        "head_lr_scale": scale}, d / "policy.pt")
            stats = {"stats_locked": True, **{k: getattr(pol, k).cpu().tolist() for k in ("q_mean", "q_std", "a_mean", "a_std", "c_mean", "c_std")}}
            (d / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
            took = time.perf_counter() - t0
            print(f"step {step}: loss {ema:.4f} | {took:.0f} s | saved {d}", flush=True)


if __name__ == "__main__":
    main()
