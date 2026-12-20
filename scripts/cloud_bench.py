#!/usr/bin/env python3
"""Two quick speed measurements for the cloud baseline, on made-up frames.

    python scripts/cloud_bench.py train            # on the rented GPU: training speed at batch 960 (paper: 6,800-7,700 examples/s)
    python scripts/cloud_bench.py plan             # on the Mac: how long one plan takes with the ResNet-34 (deadline: 50 ms)
    python scripts/cloud_bench.py plan --device cpu

`plan` on the Mac uses the Mac's GPU for a few seconds: keep the rig idle while it runs.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_imitation.resnet_policy import make_policy  # noqa: E402


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["train", "plan"])
    ap.add_argument("--arch", default="resnet34", choices=["resnet34", "tiny", "paper34", "paper_tiny"])
    ap.add_argument("--batch", type=int, default=960)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--device", default="auto", help="auto: cuda, else mps for 'plan', else cpu")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else ("mps" if args.what == "plan" and torch.backends.mps.is_available() else "cpu")
    dev = torch.device(args.device)
    pol = make_policy(args.arch).to(dev)
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)

    if args.what == "train":
        amp = dev.type == "cuda" and not args.arch.startswith("paper")
        if amp:
            torch.backends.cudnn.benchmark = True
        opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        frames = torch.randint(0, 255, (args.batch, 2, 140, 140, 3), dtype=torch.uint8, device=dev)
        q, c, m = torch.zeros(args.batch, 6, device=dev), torch.randn(args.batch, 5, 6, device=dev), torch.ones(args.batch, 5, device=dev)
        times = []
        for step in range(args.steps + 10):
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = pol.ddpm_loss(frames, q, c, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sync(dev)
            if step >= 10:
                times.append(time.perf_counter() - t0)
        ms = statistics.median(times) * 1000
        mem = f", {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of GPU memory" if amp else ""
        print(f"{name}: batch {args.batch}: {ms:.0f} ms a step = {1000 / ms:.1f} steps/s = {args.batch * 1000 / ms:.0f} examples/s{mem}")
        print("paper, two A40s: 6,800-7,700 examples/s with their custom kernels, about 2,960 with stock JAX")
    else:
        pol.eval()
        frame = torch.randint(0, 255, (1, 2, 140, 140, 3), dtype=torch.uint8)
        joints = torch.zeros(1, 6)
        times = []
        for i in range(60):
            t0 = time.perf_counter()
            chunks = pol.predict_chunks(frame.to(dev), joints.to(dev)).cpu()
            if i >= 10:
                times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        print(f"{name}: one plan (frames in, 8 candidates out): median {statistics.median(times):.1f} ms, slowest of 50: {times[-1]:.1f} ms "
              f"(deadline 50 ms; the DINOv2 network takes about 23 ms on the rig)")
        assert chunks.shape == (8, 5, 6)


if __name__ == "__main__":
    main()
