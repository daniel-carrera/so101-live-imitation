#!/usr/bin/env python3
"""Where the learner's time goes on the rented GPU, on made-up frames. Nothing here changes how the learner trains.

    python scripts/cloud_profile.py                    # every variant, 40 timed steps each

Each variant builds the network and the learner's two optimisers afresh and times whole training steps. The first
variant is the learner as it trains set-up A today; the others change one thing each. Last, one step of the first
variant is split into its parts.
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_imitation.resnet_policy import make_policy  # noqa: E402

DEV = torch.device("cuda")


def sync() -> None:
    torch.cuda.synchronize()


def batch_of(n: int):
    frames = torch.randint(0, 255, (n, 2, 140, 140, 3), dtype=torch.uint8, device=DEV)
    return frames, torch.zeros(n, 6, device=DEV), torch.randn(n, 5, 6, device=DEV), torch.ones(n, 5, device=DEV)


def build(arch: str, fused: bool = False):
    pol = make_policy(arch).to(DEV).train()
    opt = torch.optim.Adam(pol.spatial_head.parameters(), lr=3e-4, fused=fused)
    opt_planner = torch.optim.AdamW(pol.denoiser.parameters(), lr=3e-4, weight_decay=1e-4, fused=fused)
    return pol, opt, opt_planner


class GpuWatch:
    """Samples nvidia-smi's "GPU busy" percentage twice a second while a variant runs."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
            if out.isdigit():
                self.samples.append(int(out))
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._t.join()


def variant(name: str, arch: str, batch: int, amp: bool, steps: int, tf32: bool = True, fused: bool = False,
            compile_it: bool = False, jitter: bool = True) -> None:
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    torch.cuda.reset_peak_memory_stats()
    pol, opt, opt_planner = build(arch, fused)
    if not jitter:
        pol.spatial_head.jitter = {k: 0 for k in pol.spatial_head.jitter}
    loss_fn = torch.compile(pol.ddpm_loss) if compile_it else pol.ddpm_loss
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    frames, q, c, m = batch_of(batch)
    times = []
    try:
        with GpuWatch() as watch:
            for step in range(steps + 10):
                if step == 10:
                    watch.samples.clear()
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True); opt_planner.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = loss_fn(frames, q, c, m)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.step(opt_planner); scaler.update()
                sync()
                if step >= 10:
                    times.append(time.perf_counter() - t0)
    except Exception as exc:  # one variant failing must not lose the others
        print(f"{name:<58} FAILED: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        return
    ms = statistics.median(times) * 1000
    busy = f"{statistics.mean(watch.samples):.0f}%" if watch.samples else "n/a"
    print(f"{name:<58} {ms:7.1f} ms/step  {1000 / ms:5.2f} steps/s  {batch * 1000 / ms:6.0f} examples/s  "
          f"GPU busy {busy}  {torch.cuda.max_memory_allocated() / 2**30:4.1f} GB", flush=True)
    del pol, opt, opt_planner, frames
    torch.cuda.empty_cache()


def parts(arch: str, batch: int, steps: int) -> None:
    """One training step of the learner as it is, cut into its parts (each followed by a wait for the GPU)."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    pol, opt, opt_planner = build(arch)
    head = pol.spatial_head
    frames, q, c, m = batch_of(batch)
    names = ["sample 960 frames from the buffer", "pictures only: resize + colour jitter (no network)",
             "forward: whole loss (pictures + ResNet + planner)", "backward", "two optimiser steps"]
    t = {n: [] for n in names}
    store = torch.randint(0, 255, (6000, 2, 140, 140, 3), dtype=torch.uint8, device=DEV)   # about the buffer's size today
    for step in range(steps + 10):
        sync(); a = time.perf_counter()
        ix = torch.randint(0, store.shape[0], (batch,), device=DEV); fr = store[ix]
        sync(); b = time.perf_counter()
        with torch.no_grad():   # the picture work on its own, as the head's forward does it before the first layer
            import torch.nn.functional as F
            from live_imitation.resnet_policy import colour_jitter
            x = fr.reshape(batch * 2, 140, 140, 3).permute(0, 3, 1, 2).float() / 255.0
            if head.img_size != 140:
                x = F.interpolate(x, size=(head.img_size, head.img_size), mode="bilinear", antialias=True, align_corners=False)
            if any(head.jitter.values()):
                x = colour_jitter(x, **head.jitter)
        sync(); c0 = time.perf_counter()
        opt.zero_grad(set_to_none=True); opt_planner.zero_grad(set_to_none=True)
        loss = pol.ddpm_loss(fr, q, c, m)
        sync(); d = time.perf_counter()
        loss.backward()
        sync(); e = time.perf_counter()
        opt.step(); opt_planner.step()
        sync(); f = time.perf_counter()
        if step >= 10:
            for n, v in zip(names, (b - a, c0 - b, d - c0, e - d, f - e)):
                t[n].append(v * 1000)
    print(f"\nOne step of '{arch}' at batch {batch}, in parts (median ms). img_size {head.img_size}, jitter {head.jitter}")
    for n in names:
        print(f"  {n:<52} {statistics.median(t[n]):7.1f} ms")
    n_par = sum(p.numel() for p in pol.parameters()) / 1e6
    print(f"  weights: {n_par:.1f} million | CPU threads {torch.get_num_threads()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    print(f"{torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}\n", flush=True)
    s = args.steps
    variant("1. A as it trains now: paper34, full precision", "paper34", 960, False, s)
    variant("2. the same, TF32 off (strict 32-bit arithmetic)", "paper34", 960, False, s, tf32=False)
    variant("3. the same as 1, fused optimisers", "paper34", 960, False, s, fused=True)
    variant("4. the same as 1, no colour jitter", "paper34", 960, False, s, jitter=False)
    variant("5. the same as 1, batch 480", "paper34", 480, False, s)
    variant("6. the same as 1, mixed precision", "paper34", 960, True, s)
    variant("7. B as it would train: resnet34, mixed precision", "resnet34", 960, True, s)
    variant("8. B's network, full precision", "resnet34", 960, False, s)
    parts("paper34", 960, s)
    print("", flush=True)
    variant("9. the same as 1, compiled (torch.compile)", "paper34", 960, False, s, compile_it=True)
    print("\npaper, two A40s: 6,800-7,700 examples/s with their custom kernels, about 2,960 with stock JAX")
