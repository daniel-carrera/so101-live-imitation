"""Benchmark local Apple Silicon (MPS) training and inference for SO-101 live imitation.

Compares:
1. Scratch ResNet-34 + 3x512 MLP Denoiser (exact policy.Policy architecture) end-to-end DDPM training.
2. Frozen DINOv2-Small (ViT-S/14) + lightweight trainable spatial head + exact 3x512 MLP Denoiser:
   A) Live inference latency (140x140 and 112x112, fp32 and fp16).
   B) Cached-patch training throughput (fp16 patch grids in unified memory, training head + denoiser).
   C) RAM footprint calculations for 1k / 10k / 30k cached frames.
3. Interleaved live inference + 5-step cached-MLP training blocks on MPS.

No robot motors, no cloud, no network downloads required.
"""
import gc
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from policy import Denoiser, Encoder, Policy, schedule

STANFORD_A40_SAMPLES_PER_SEC_LOW = 7600.0
STANFORD_A40_SAMPLES_PER_SEC_HIGH = 8200.0
STANFORD_A40_SAMPLES_PER_SEC_MID = 7900.0
STANFORD_A40_GRAD_STEPS_PER_SEC = 8.0
STANFORD_A40_BATCH_SIZE = 960
DEADLINE_MS = 50.0
TICK_MS = 200.0


def stats(values):
    arr = np.asarray(values, dtype=np.float64)
    p = np.percentile(arr, [0, 50, 95, 99, 100])
    return {
        "min": round(float(p[0]), 3),
        "median": round(float(p[1]), 3),
        "mean": round(float(arr.mean()), 3),
        "p95": round(float(p[2]), 3),
        "p99": round(float(p[3]), 3),
        "max": round(float(p[4]), 3),
    }


def clear_mps():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def mps_mem_mib():
    return (
        torch.mps.current_allocated_memory() / (2**20),
        torch.mps.driver_allocated_memory() / (2**20),
    )


def ddpm_alpha_schedule(device):
    t = np.arange(1, 11)
    alpha = np.cumprod(np.exp(-0.1 / 10 - 0.5 * 9.9 * (2 * t - 1) / 100))
    sqrt_alpha = torch.tensor(np.sqrt(alpha), dtype=torch.float32, device=device)
    sqrt_one_minus_alpha = torch.tensor(np.sqrt(1.0 - alpha), dtype=torch.float32, device=device)
    return sqrt_alpha, sqrt_one_minus_alpha


class ViTBlock(nn.Module):
    """Standard DINOv2 ViT block with pre-LN, SDPA attention, GELU MLP, and LayerScale."""

    def __init__(self, dim=384, num_heads=6, mlp_ratio=4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ls1 = nn.Parameter(torch.ones(dim) * 1e-5)

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        self.ls2 = nn.Parameter(torch.ones(dim) * 1e-5)

    def forward(self, x):
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.ls1 * self.proj(attn)

        h2 = self.norm2(x)
        x = x + self.ls2 * self.fc2(self.act(self.fc1(h2)))
        return x


class DINOv2Small(nn.Module):
    """Pure-PyTorch ViT-S/14 (12 layers, dim 384, 6 heads, patch 14) with random weights."""

    def __init__(self, img_size=140, patch_size=14, embed_dim=384, depth=12, num_heads=6):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.num_patches, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([ViTBlock(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward_patches(self, images_bhwc_u8):
        """Encode (V, H, W, 3) uint8 images into (V, 384, grid, grid) spatial patch maps."""
        x = images_bhwc_u8.permute(0, 3, 1, 2).to(dtype=self.mean.dtype) / 255.0
        x = (x - self.mean) / self.std
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (V, N, 384)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        x = torch.cat((cls, tokens), dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        patches = x[:, 1:, :].transpose(1, 2).reshape(
            x.shape[0], self.embed_dim, self.grid_size, self.grid_size
        )
        return patches


class SpatialHead(nn.Module):
    """Spatial-preserving trainable projection from 2-view DINOv2 patch grids to 512-d obs."""

    def __init__(self, grid_size, in_channels=384 * 2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=1, bias=False),
            nn.GroupNorm(8, 128, eps=1e-6),
            nn.SiLU(),
            nn.Conv2d(128, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32, eps=1e-6),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(32 * grid_size * grid_size, 512),
            nn.LayerNorm(512, eps=1e-6),
            nn.Tanh(),
        )

    def forward(self, patches):
        # patches: (B, 2, 384, H, W)
        b, v, c, h, w = patches.shape
        x = self.conv(patches.reshape(b, v * c, h, w))
        return self.proj(x.flatten(1))


class DINOv2Policy(nn.Module):
    """Frozen ViT-S/14 + SpatialHead + exact Denoiser MLP from policy.py."""

    def __init__(self, img_size=140, vit_dtype=torch.float32):
        super().__init__()
        self.img_size = img_size
        self.grid_size = img_size // 14
        self.vit_dtype = vit_dtype
        self.vit = DINOv2Small(img_size=img_size)
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.eval()
        if vit_dtype == torch.float16:
            self.vit.half()

        self.spatial_head = SpatialHead(self.grid_size)
        self.denoiser = Denoiser()
        self.coefficients = list(schedule())
        self.register_buffer("times", torch.arange(9, -1, -1, dtype=torch.float32)[:, None, None].repeat(1, 8, 1))
        self.register_buffer("q_mean", torch.zeros(6))
        self.register_buffer("q_std", torch.ones(6))
        self.register_buffer("a_mean", torch.zeros(6))
        self.register_buffer("a_std", torch.ones(6))

    @torch.inference_mode()
    def predict(self, views_2hwc_u8, joints_1x6, noise_10x8x30):
        patches = self.vit.forward_patches(views_2hwc_u8).unsqueeze(0).float()  # (1, 2, 384, G, G)
        z = self.spatial_head(patches)
        q = (joints_1x6 - self.q_mean) / self.q_std
        obs = torch.cat((z, q), dim=1).expand(8, -1)
        x = noise_10x8x30[0]
        for i, (signal, scale, prev, direction, sigma) in enumerate(self.coefficients):
            eps = self.denoiser(obs, x, self.times[i])
            clean = ((x - scale * eps) / signal).clamp(-8, 8)
            if sigma:
                eps = (x - signal * clean) / scale
                x = prev * clean + direction * eps + sigma * noise_10x8x30[i + 1]
        return clean.view(8, 5, 6) * self.a_std + self.a_mean


def benchmark_scratch_resnet_training(device, batch_sizes=(32, 64, 128, 240), warmup=10, steps=40):
    print("\n=== 1. Scratch ResNet-34 + 3x512 MLP Denoiser Training (MPS) ===", flush=True)
    sqrt_alpha, sqrt_one_minus_alpha = ddpm_alpha_schedule(device)
    results = {}

    for precision in ("fp32", "amp_fp16"):
        use_amp = precision == "amp_fp16"
        results[precision] = {}
        for bs in batch_sizes:
            clear_mps()
            try:
                encoder = Encoder().to(device=device, memory_format=torch.channels_last)
                denoiser = Denoiser().to(device=device)
                encoder.train()
                denoiser.train()
                params = list(encoder.parameters()) + list(denoiser.parameters())
                n_params = sum(p.numel() for p in params)
                opt = torch.optim.Adam(params, lr=3e-4)

                # Pre-allocated synthetic batch tensors on MPS (uint8 images + float32 joints/actions)
                images = torch.randint(0, 256, (bs, 128, 128, 6), dtype=torch.uint8, device=device)
                joints = torch.randn(bs, 6, dtype=torch.float32, device=device)
                actions = torch.randn(bs, 30, dtype=torch.float32, device=device)

                def run_step(track_mem=False):
                    l = torch.randint(0, 10, (bs,), device=device)
                    t_in = l.float().unsqueeze(1)
                    eps = torch.randn(bs, 30, dtype=torch.float32, device=device)
                    noisy = sqrt_alpha[l].unsqueeze(1) * actions + sqrt_one_minus_alpha[l].unsqueeze(1) * eps

                    opt.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.autocast("mps", dtype=torch.float16):
                            z = encoder(images)
                            obs = torch.cat((z, joints), dim=1)
                            pred = denoiser(obs, noisy, t_in)
                            loss = F.mse_loss(pred.float(), eps)
                    else:
                        z = encoder(images)
                        obs = torch.cat((z, joints), dim=1)
                        pred = denoiser(obs, noisy, t_in)
                        loss = F.mse_loss(pred, eps)

                    peak_alloc, peak_driver = (0.0, 0.0)
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)

                    loss.backward()
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)

                    opt.step()
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)
                    return loss, peak_alloc, peak_driver

                finite = True
                for _ in range(warmup):
                    loss, _, _ = run_step(track_mem=False)
                torch.mps.synchronize()
                if not torch.isfinite(loss).item():
                    finite = False

                step_times_ms = []
                peak_alloc_mib = 0.0
                peak_driver_mib = 0.0
                t_all_start = time.perf_counter()
                for _ in range(steps):
                    t0 = time.perf_counter()
                    loss, pa, pd = run_step(track_mem=True)
                    torch.mps.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    step_times_ms.append(dt_ms)
                    peak_alloc_mib = max(peak_alloc_mib, pa)
                    peak_driver_mib = max(peak_driver_mib, pd)
                t_all_s = time.perf_counter() - t_all_start

                if not torch.isfinite(loss).item():
                    finite = False
                for p in params:
                    if not torch.isfinite(p).all().item():
                        finite = False
                        break

                st = stats(step_times_ms)
                samples_per_sec_median = bs / (st["median"] / 1000.0)
                samples_per_sec_mean = (bs * steps) / t_all_s
                grad_steps_per_sec = 1000.0 / st["median"]

                entry = {
                    "batch_size": bs,
                    "precision": precision,
                    "trainable_params": n_params,
                    "finite": finite,
                    "final_loss": round(float(loss.item()), 5) if finite else None,
                    "step_ms": st,
                    "samples_per_sec_median": round(samples_per_sec_median, 1),
                    "samples_per_sec_mean": round(samples_per_sec_mean, 1),
                    "grad_steps_per_sec": round(grad_steps_per_sec, 2),
                    "pct_of_stanford_a40_mid": round(100.0 * samples_per_sec_median / STANFORD_A40_SAMPLES_PER_SEC_MID, 2),
                    "vs_stanford_slowdown_x": round(STANFORD_A40_SAMPLES_PER_SEC_MID / samples_per_sec_median, 2),
                    "peak_mps_allocated_MiB": round(peak_alloc_mib, 1),
                    "peak_mps_driver_MiB": round(peak_driver_mib, 1),
                }
                results[precision][str(bs)] = entry
                print(
                    f"  [{precision:8s} bs={bs:3d}] med={st['median']:7.2f} ms  p95={st['p95']:7.2f} ms  "
                    f"{samples_per_sec_median:7.1f} samp/s ({grad_steps_per_sec:5.2f} steps/s)  "
                    f"alloc={peak_alloc_mib:7.1f} MiB  driver={peak_driver_mib:7.1f} MiB  finite={finite}",
                    flush=True,
                )
                del encoder, denoiser, opt, images, joints, actions, params
            except Exception as exc:
                results[precision][str(bs)] = {"batch_size": bs, "precision": precision, "error": str(exc)}
                print(f"  [{precision:8s} bs={bs:3d}] ERROR: {exc}", flush=True)
            finally:
                clear_mps()
    return results


@torch.inference_mode()
def benchmark_inference(device, warmup=30, iters=200):
    print("\n=== 2A. Live Inference Latency (batch=1, 2 views, 10 DDIM steps x 8 chunks + CPU readback) ===", flush=True)
    results = {}

    # Baseline: Scratch ResNet-34 Policy (exact policy.py)
    clear_mps()
    states = np.zeros((10, 6), dtype=np.float32)
    actions = np.zeros((10, 6), dtype=np.float32)
    resnet_policy = Policy(states, actions).eval().to(device=device, memory_format=torch.channels_last)
    img_cpu = torch.randint(0, 256, (1, 128, 128, 6), dtype=torch.uint8)
    joints_cpu = torch.randn(1, 6, dtype=torch.float32)
    for _ in range(warmup):
        noise = torch.randn(10, 8, 30, device=device)
        _ = resnet_policy(img_cpu.to(device), joints_cpu.to(device), noise).cpu().numpy()
        torch.mps.synchronize()
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        noise = torch.randn(10, 8, 30, device=device)
        out = resnet_policy(img_cpu.to(device), joints_cpu.to(device), noise).cpu().numpy()
        torch.mps.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert out.shape == (8, 5, 6) and np.isfinite(out).all()
    alloc, drv = mps_mem_mib()
    st = stats(times_ms)
    results["scratch_resnet34_fp32_128"] = {
        "model": "ResNet-34 + 3x512 Denoiser (policy.Policy)",
        "img_size": 128,
        "dtype": "fp32",
        "total_params": sum(p.numel() for p in resnet_policy.parameters()),
        "inference_ms": st,
        "headroom_50ms_median": round(DEADLINE_MS - st["median"], 3),
        "misses_50ms": int(np.sum(np.asarray(times_ms) >= DEADLINE_MS)),
        "mps_allocated_MiB": round(alloc, 1),
        "mps_driver_MiB": round(drv, 1),
    }
    print(
        f"  [ResNet34 fp32 128] med={st['median']:6.2f} ms  p95={st['p95']:6.2f} ms  p99={st['p99']:6.2f} ms  "
        f"max={st['max']:6.2f} ms  alloc={alloc:.1f} MiB",
        flush=True,
    )
    del resnet_policy
    clear_mps()

    # Frozen DINOv2-S/14 + SpatialHead + Denoiser
    for img_size in (140, 112):
        for dtype_name, vit_dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            clear_mps()
            key = f"dinov2s_{dtype_name}_{img_size}"
            policy = DINOv2Policy(img_size=img_size, vit_dtype=vit_dtype).eval().to(device=device)
            # Re-ensure vit dtype after .to(device)
            if vit_dtype == torch.float16:
                policy.vit.half()
            views_cpu = torch.randint(0, 256, (2, img_size, img_size, 3), dtype=torch.uint8)
            joints_cpu = torch.randn(1, 6, dtype=torch.float32)

            for _ in range(warmup):
                noise = torch.randn(10, 8, 30, device=device)
                _ = policy.predict(views_cpu.to(device), joints_cpu.to(device), noise).cpu().numpy()
                torch.mps.synchronize()

            # Total end-to-end inference (H2D + ViT + SpatialHead + 10 DDIM + D2H + sync)
            total_ms = []
            for _ in range(iters):
                t0 = time.perf_counter()
                noise = torch.randn(10, 8, 30, device=device)
                out = policy.predict(views_cpu.to(device), joints_cpu.to(device), noise).cpu().numpy()
                torch.mps.synchronize()
                total_ms.append((time.perf_counter() - t0) * 1000.0)
            assert out.shape == (8, 5, 6) and np.isfinite(out).all()

            # Stage breakdown (100 iters, synchronized per stage for diagnostic attribution)
            vit_ms, head_ms, ddim_ms = [], [], []
            for _ in range(100):
                t0 = time.perf_counter()
                views_mps = views_cpu.to(device)
                patches = policy.vit.forward_patches(views_mps).unsqueeze(0).float()
                torch.mps.synchronize()
                t1 = time.perf_counter()

                z = policy.spatial_head(patches)
                torch.mps.synchronize()
                t2 = time.perf_counter()

                q = (joints_cpu.to(device) - policy.q_mean) / policy.q_std
                obs = torch.cat((z, q), dim=1).expand(8, -1)
                noise = torch.randn(10, 8, 30, device=device)
                x = noise[0]
                for i, (signal, scale, prev, direction, sigma) in enumerate(policy.coefficients):
                    eps = policy.denoiser(obs, x, policy.times[i])
                    clean = ((x - scale * eps) / signal).clamp(-8, 8)
                    if sigma:
                        eps = (x - signal * clean) / scale
                        x = prev * clean + direction * eps + sigma * noise[i + 1]
                _ = (clean.view(8, 5, 6) * policy.a_std + policy.a_mean).cpu().numpy()
                torch.mps.synchronize()
                t3 = time.perf_counter()

                vit_ms.append((t1 - t0) * 1000.0)
                head_ms.append((t2 - t1) * 1000.0)
                ddim_ms.append((t3 - t2) * 1000.0)

            alloc, drv = mps_mem_mib()
            st = stats(total_ms)
            vit_params = sum(p.numel() for p in policy.vit.parameters())
            head_params = sum(p.numel() for p in policy.spatial_head.parameters())
            denoiser_params = sum(p.numel() for p in policy.denoiser.parameters())
            results[key] = {
                "img_size": img_size,
                "grid_size": img_size // 14,
                "patches_per_view": (img_size // 14) ** 2,
                "vit_dtype": dtype_name,
                "vit_params": vit_params,
                "spatial_head_params": head_params,
                "denoiser_params": denoiser_params,
                "trainable_params": head_params + denoiser_params,
                "total_params": vit_params + head_params + denoiser_params,
                "inference_ms": st,
                "breakdown_median_ms": {
                    "vit_2views": stats(vit_ms)["median"],
                    "spatial_head": stats(head_ms)["median"],
                    "ddim_10steps_8chunks_readback": stats(ddim_ms)["median"],
                },
                "headroom_50ms_median": round(DEADLINE_MS - st["median"], 3),
                "misses_50ms": int(np.sum(np.asarray(total_ms) >= DEADLINE_MS)),
                "mps_allocated_MiB": round(alloc, 1),
                "mps_driver_MiB": round(drv, 1),
            }
            print(
                f"  [DINOv2-S {dtype_name:4s} {img_size}] med={st['median']:6.2f} ms  p95={st['p95']:6.2f} ms  "
                f"p99={st['p99']:6.2f} ms  max={st['max']:6.2f} ms  "
                f"(ViT={stats(vit_ms)['median']:.2f}, head={stats(head_ms)['median']:.2f}, "
                f"DDIM={stats(ddim_ms)['median']:.2f})  alloc={alloc:.1f} MiB",
                flush=True,
            )
            del policy
            clear_mps()
    return results


def benchmark_cached_patch_training(device, batch_sizes=(64, 256, 512, 960), warmup=10, steps=40):
    print("\n=== 2B. Cached-Patch Training Throughput (SpatialHead + 3x512 Denoiser, Frozen ViT) ===", flush=True)
    sqrt_alpha, sqrt_one_minus_alpha = ddpm_alpha_schedule(device)
    results = {}

    # Test both 140x140 (10x10 patches) and 112x112 (8x8 patches), in fp32 and amp_fp16,
    # with a realistic 4,096-frame fp16 patch replay cache resident on MPS (unified memory).
    # Also test CPU-resident fp16 cache + random gather + H2D transfer for 140x140 fp32 to quantify copy cost.
    configs = [
        ("grid10_fp32_mps_cache", 10, False, "mps"),
        ("grid10_amp_fp16_mps_cache", 10, True, "mps"),
        ("grid10_fp32_cpu_cache", 10, False, "cpu"),
        ("grid8_fp32_mps_cache", 8, False, "mps"),
        ("grid8_amp_fp16_mps_cache", 8, True, "mps"),
    ]
    cache_frames = 4096

    for cfg_name, grid_size, use_amp, cache_loc in configs:
        results[cfg_name] = {}
        print(f"  -- Config: {cfg_name} (grid={grid_size}x{grid_size}, amp={use_amp}, cache={cache_loc}) --", flush=True)
        for bs in batch_sizes:
            clear_mps()
            try:
                head = SpatialHead(grid_size).to(device)
                denoiser = Denoiser().to(device)
                head.train()
                denoiser.train()
                params = list(head.parameters()) + list(denoiser.parameters())
                n_params = sum(p.numel() for p in params)
                opt = torch.optim.Adam(params, lr=3e-4)

                # Realistic replay buffer of fp16 patch grids + joints + actions
                patch_cache = torch.randn(
                    cache_frames, 2, 384, grid_size, grid_size, dtype=torch.float16, device=cache_loc
                )
                joints_cache = torch.randn(cache_frames, 6, dtype=torch.float32, device=cache_loc)
                actions_cache = torch.randn(cache_frames, 30, dtype=torch.float32, device=cache_loc)

                def run_step(track_mem=False):
                    if cache_loc == "mps":
                        idx = torch.randint(0, cache_frames, (bs,), device=device)
                        patches = patch_cache[idx]
                        joints = joints_cache[idx]
                        actions = actions_cache[idx]
                    else:
                        idx = torch.randint(0, cache_frames, (bs,))
                        patches = patch_cache[idx].to(device, non_blocking=False)
                        joints = joints_cache[idx].to(device, non_blocking=False)
                        actions = actions_cache[idx].to(device, non_blocking=False)

                    l = torch.randint(0, 10, (bs,), device=device)
                    t_in = l.float().unsqueeze(1)
                    eps = torch.randn(bs, 30, dtype=torch.float32, device=device)
                    noisy = sqrt_alpha[l].unsqueeze(1) * actions + sqrt_one_minus_alpha[l].unsqueeze(1) * eps

                    opt.zero_grad(set_to_none=True)
                    if use_amp:
                        with torch.autocast("mps", dtype=torch.float16):
                            z = head(patches)
                            obs = torch.cat((z, joints), dim=1)
                            pred = denoiser(obs, noisy, t_in)
                            loss = F.mse_loss(pred.float(), eps)
                    else:
                        z = head(patches.float())
                        obs = torch.cat((z, joints), dim=1)
                        pred = denoiser(obs, noisy, t_in)
                        loss = F.mse_loss(pred, eps)

                    peak_alloc, peak_driver = (0.0, 0.0)
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)

                    loss.backward()
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)

                    opt.step()
                    if track_mem:
                        a, d = mps_mem_mib()
                        peak_alloc, peak_driver = max(peak_alloc, a), max(peak_driver, d)
                    return loss, peak_alloc, peak_driver

                finite = True
                for _ in range(warmup):
                    loss, _, _ = run_step(track_mem=False)
                torch.mps.synchronize()
                if not torch.isfinite(loss).item():
                    finite = False

                step_times_ms = []
                peak_alloc_mib = 0.0
                peak_driver_mib = 0.0
                t_all_start = time.perf_counter()
                for _ in range(steps):
                    t0 = time.perf_counter()
                    loss, pa, pd = run_step(track_mem=True)
                    torch.mps.synchronize()
                    step_times_ms.append((time.perf_counter() - t0) * 1000.0)
                    peak_alloc_mib = max(peak_alloc_mib, pa)
                    peak_driver_mib = max(peak_driver_mib, pd)
                t_all_s = time.perf_counter() - t_all_start

                if not torch.isfinite(loss).item():
                    finite = False
                for p in params:
                    if not torch.isfinite(p).all().item():
                        finite = False
                        break

                st = stats(step_times_ms)
                samples_per_sec_median = bs / (st["median"] / 1000.0)
                samples_per_sec_mean = (bs * steps) / t_all_s
                grad_steps_per_sec = 1000.0 / st["median"]

                entry = {
                    "batch_size": bs,
                    "grid_size": grid_size,
                    "precision": "amp_fp16" if use_amp else "fp32",
                    "cache_location": cache_loc,
                    "cache_frames": cache_frames,
                    "trainable_params": n_params,
                    "finite": finite,
                    "final_loss": round(float(loss.item()), 5) if finite else None,
                    "step_ms": st,
                    "samples_per_sec_median": round(samples_per_sec_median, 1),
                    "samples_per_sec_mean": round(samples_per_sec_mean, 1),
                    "grad_steps_per_sec": round(grad_steps_per_sec, 2),
                    "vs_stanford_a40_mid_x": round(samples_per_sec_median / STANFORD_A40_SAMPLES_PER_SEC_MID, 2),
                    "peak_mps_allocated_MiB": round(peak_alloc_mib, 1),
                    "peak_mps_driver_MiB": round(peak_driver_mib, 1),
                }
                results[cfg_name][str(bs)] = entry
                print(
                    f"    [bs={bs:3d}] med={st['median']:6.2f} ms  p95={st['p95']:6.2f} ms  "
                    f"{samples_per_sec_median:8.1f} samp/s ({grad_steps_per_sec:6.2f} steps/s, "
                    f"{entry['vs_stanford_a40_mid_x']:5.2f}x A40)  alloc={peak_alloc_mib:7.1f} MiB  finite={finite}",
                    flush=True,
                )
                del head, denoiser, opt, patch_cache, joints_cache, actions_cache, params
            except Exception as exc:
                results[cfg_name][str(bs)] = {"batch_size": bs, "error": str(exc)}
                print(f"    [bs={bs:3d}] ERROR: {exc}", flush=True)
            finally:
                clear_mps()
    return results


def compute_ram_footprint(total_ram_gb=128):
    footprint = {}
    for img_size in (140, 112):
        g = img_size // 14
        bytes_per_frame = 2 * 384 * g * g * 2  # fp16 = 2 bytes
        # Also include small metadata (joints 6*f32 + action chunk 30*f32 = 144 bytes)
        meta_bytes_per_frame = (6 + 30) * 4
        entry = {
            "img_size": img_size,
            "patch_shape": [2, 384, g, g],
            "dtype": "float16",
            "bytes_per_frame": bytes_per_frame,
            "kib_per_frame": round(bytes_per_frame / 1024.0, 2),
            "counts": {},
        }
        for n in (1000, 10000, 30000):
            total_bytes = n * bytes_per_frame
            total_with_meta = n * (bytes_per_frame + meta_bytes_per_frame)
            entry["counts"][str(n)] = {
                "frames": n,
                "minutes_at_5hz": round(n / (5 * 60), 1),
                "minutes_at_20hz": round(n / (20 * 60), 1),
                "patches_MB_decimal": round(total_bytes / 1e6, 2),
                "patches_MiB_binary": round(total_bytes / (2**20), 2),
                "patches_GiB_binary": round(total_bytes / (2**30), 3),
                "with_state_action_GiB": round(total_with_meta / (2**30), 3),
                "pct_of_128GiB_ram": round(100.0 * total_bytes / (total_ram_gb * (2**30)), 3),
            }
        footprint[f"{img_size}x{img_size}"] = entry
    return footprint


def benchmark_interleaved(device, train_batch_sizes=(256, 512, 960), train_steps_per_block=5, cycles=40, warmup=5):
    print(
        f"\n=== 3. Bonus: Interleaved Live Inference + {train_steps_per_block}-Step Cached Training Blocks (MPS) ===",
        flush=True,
    )
    sqrt_alpha, sqrt_one_minus_alpha = ddpm_alpha_schedule(device)
    results = {}

    for bs in train_batch_sizes:
        for sync_before_infer in (True, False):
            clear_mps()
            mode_name = f"bs{bs}_{'synced' if sync_before_infer else 'pipelined'}"
            # Use 140x140 fp16 frozen DINOv2-S + fp32 SpatialHead + fp32 Denoiser (shared weights!)
            policy = DINOv2Policy(img_size=140, vit_dtype=torch.float16).to(device)
            policy.vit.half().eval()
            policy.spatial_head.train()
            policy.denoiser.train()

            train_params = list(policy.spatial_head.parameters()) + list(policy.denoiser.parameters())
            opt = torch.optim.Adam(train_params, lr=3e-4)

            cache_frames = 4096
            patch_cache = torch.randn(cache_frames, 2, 384, 10, 10, dtype=torch.float16, device=device)
            joints_cache = torch.randn(cache_frames, 6, dtype=torch.float32, device=device)
            actions_cache = torch.randn(cache_frames, 30, dtype=torch.float32, device=device)

            views_cpu = torch.randint(0, 256, (2, 140, 140, 3), dtype=torch.uint8)
            joints_cpu = torch.randn(1, 6, dtype=torch.float32)

            def train_block():
                policy.spatial_head.train()
                policy.denoiser.train()
                for _ in range(train_steps_per_block):
                    idx = torch.randint(0, cache_frames, (bs,), device=device)
                    patches = patch_cache[idx].float()
                    joints = joints_cache[idx]
                    actions = actions_cache[idx]
                    l = torch.randint(0, 10, (bs,), device=device)
                    t_in = l.float().unsqueeze(1)
                    eps = torch.randn(bs, 30, dtype=torch.float32, device=device)
                    noisy = sqrt_alpha[l].unsqueeze(1) * actions + sqrt_one_minus_alpha[l].unsqueeze(1) * eps

                    opt.zero_grad(set_to_none=True)
                    z = policy.spatial_head(patches)
                    obs = torch.cat((z, joints), dim=1)
                    pred = policy.denoiser(obs, noisy, t_in)
                    loss = F.mse_loss(pred, eps)
                    loss.backward()
                    opt.step()

            def infer_once():
                policy.spatial_head.eval()
                policy.denoiser.eval()
                with torch.inference_mode():
                    noise = torch.randn(10, 8, 30, device=device)
                    out = policy.predict(views_cpu.to(device), joints_cpu.to(device), noise).cpu().numpy()
                torch.mps.synchronize()
                return out

            # Measure standalone inference right before interleaving (same model instance)
            for _ in range(15):
                infer_once()
            standalone_ms = []
            for _ in range(50):
                t0 = time.perf_counter()
                infer_once()
                standalone_ms.append((time.perf_counter() - t0) * 1000.0)

            # Warmup interleaved cycles
            for _ in range(warmup):
                train_block()
                if sync_before_infer:
                    torch.mps.synchronize()
                infer_once()

            train_block_ms = []
            infer_interleaved_ms = []
            cycle_ms = []
            for _ in range(cycles):
                tc0 = time.perf_counter()
                train_block()
                if sync_before_infer:
                    torch.mps.synchronize()
                t_inf0 = time.perf_counter()
                out = infer_once()
                t_inf1 = time.perf_counter()
                assert out.shape == (8, 5, 6) and np.isfinite(out).all()
                train_block_ms.append((t_inf0 - tc0) * 1000.0)
                infer_interleaved_ms.append((t_inf1 - t_inf0) * 1000.0)
                cycle_ms.append((t_inf1 - tc0) * 1000.0)

            st_standalone = stats(standalone_ms)
            st_inf = stats(infer_interleaved_ms)
            st_train = stats(train_block_ms)
            st_cycle = stats(cycle_ms)
            overhead_ms = round(st_inf["median"] - st_standalone["median"], 3)
            # How many 5-step training blocks fit inside the remaining 200ms - infer_p95 budget?
            remaining_budget_ms = max(0.0, TICK_MS - st_inf["p95"])
            max_steps_per_tick = int(remaining_budget_ms // (st_train["median"] / train_steps_per_block))
            sustained_samples_per_sec = max_steps_per_tick * bs * 5.0  # 5 ticks/sec

            alloc, drv = mps_mem_mib()
            results[mode_name] = {
                "train_batch_size": bs,
                "train_steps_per_block": train_steps_per_block,
                "sync_before_infer": sync_before_infer,
                "cycles": cycles,
                "standalone_infer_ms": st_standalone,
                "interleaved_infer_ms": st_inf,
                "infer_overhead_median_ms": overhead_ms,
                "infer_misses_50ms": int(np.sum(np.asarray(infer_interleaved_ms) >= DEADLINE_MS)),
                "train_block_ms": st_train,
                "per_train_step_ms_median": round(st_train["median"] / train_steps_per_block, 3),
                "full_cycle_ms": st_cycle,
                "fits_200ms_tick": st_cycle["p95"] < TICK_MS,
                "max_train_steps_per_200ms_tick_est": max_steps_per_tick,
                "sustained_samples_per_sec_at_5hz_est": round(sustained_samples_per_sec, 1),
                "mps_allocated_MiB": round(alloc, 1),
                "mps_driver_MiB": round(drv, 1),
            }
            print(
                f"  [{mode_name:16s}] standalone_inf={st_standalone['median']:5.2f} ms  "
                f"interleaved_inf={st_inf['median']:5.2f} ms (p95={st_inf['p95']:5.2f}, max={st_inf['max']:5.2f}, "
                f"ovh={overhead_ms:+5.2f} ms, misses={results[mode_name]['infer_misses_50ms']})  "
                f"5-step_train={st_train['median']:6.2f} ms  cycle_p95={st_cycle['p95']:6.2f} ms  "
                f"sustained_5Hz≈{sustained_samples_per_sec:,.0f} samp/s",
                flush=True,
            )
            del policy, opt, patch_cache, joints_cache, actions_cache, train_params
            clear_mps()
    return results


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for this benchmark.")
    device = torch.device("mps")
    torch.manual_seed(101)
    np.random.seed(101)

    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ram_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (2**30)
    recommended_mps_gib = round(torch.mps.recommended_max_memory() / (2**30), 2)

    print(
        f"Device: {chip} | Unified RAM: {ram_gb} GB | MPS recommended max: {recommended_mps_gib} GiB | "
        f"PyTorch: {torch.__version__} | macOS: {platform.mac_ver()[0]}",
        flush=True,
    )

    t_start = time.perf_counter()
    report = {
        "system": {
            "chip": chip,
            "unified_ram_gb": ram_gb,
            "mps_recommended_max_GiB": recommended_mps_gib,
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "mps",
            "seed": 101,
        },
        "reference_stanford_2xA40": {
            "samples_per_sec_range": [STANFORD_A40_SAMPLES_PER_SEC_LOW, STANFORD_A40_SAMPLES_PER_SEC_HIGH],
            "samples_per_sec_mid": STANFORD_A40_SAMPLES_PER_SEC_MID,
            "grad_steps_per_sec": STANFORD_A40_GRAD_STEPS_PER_SEC,
            "batch_size": STANFORD_A40_BATCH_SIZE,
            "live_deadline_ms": DEADLINE_MS,
            "control_tick_ms": TICK_MS,
        },
    }

    report["scratch_resnet34_training"] = benchmark_scratch_resnet_training(device)
    report["live_inference"] = benchmark_inference(device)
    report["cached_patch_training"] = benchmark_cached_patch_training(device)
    report["cached_patch_ram_footprint"] = compute_ram_footprint(total_ram_gb=ram_gb)
    report["interleaved_infer_and_train"] = benchmark_interleaved(device)
    report["total_benchmark_elapsed_s"] = round(time.perf_counter() - t_start, 2)

    out_path = Path(__file__).resolve().parent / "results" / "train_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full benchmark results to {out_path} in {report['total_benchmark_elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
