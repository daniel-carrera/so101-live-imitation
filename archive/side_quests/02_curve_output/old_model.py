"""Gate 1: Frozen DINOv2-Small (fused SDPA + pre-interpolated pos_embed) + SpatialHead + 3x512 MLP.

Decisions locked in Gate 1:
- 1.1A: 140x140 centered square crops -> 10x10 DINOv2 ViT-S/14 patch grid (384-d per patch).
- 1.2A: Conv2d bottleneck (768 -> 128 -> 32) + Flatten -> Linear(3200, 512) + LN + Tanh.
- 1.3B: Lock joint/action mean & std after the first N=2 successful episodes, then freeze.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DINOV2_VITS14_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
DINOV2_VITS14_CACHE = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth"


class Denoiser(nn.Module):
    """Stanford Live Imitation 3x512 residual LayerNorm+SiLU DDPM noise-prediction MLP."""

    def __init__(self):
        super().__init__()
        self.fourier = nn.Parameter(torch.randn(1, 64) * 0.2)
        self.condition = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        self.input_layer = nn.Linear(30 + 512 + 6 + 256, 512)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(512, eps=1e-6),
                    nn.Linear(512, 2048),
                    nn.SiLU(),
                    nn.Linear(2048, 512),
                )
                for _ in range(3)
            ]
        )
        self.output_layer = nn.Sequential(nn.SiLU(), nn.Linear(512, 30))

    def forward(self, observation: torch.Tensor, noisy: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        phase = (2.0 * math.pi * level) @ self.fourier
        cond = self.condition(torch.cat((phase.cos(), phase.sin()), dim=1))
        h = self.input_layer(torch.cat((noisy, observation, cond), dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.output_layer(h)


def schedule():
    """Variance-preserving 10-step DDPM/DDIM (eta=1) reverse coefficients."""
    t = np.arange(1, 11)
    alpha = np.cumprod(np.exp(-0.1 / 10 - 0.5 * 9.9 * (2 * t - 1) / 100))
    for i in reversed(range(10)):
        a = alpha[i]
        prev = alpha[i - 1] if i else 1.0
        sigma = math.sqrt((1.0 - prev) / (1.0 - a) * (1.0 - a / prev))
        yield (
            math.sqrt(a),
            math.sqrt(1.0 - a),
            math.sqrt(prev),
            math.sqrt(max(0.0, 1.0 - prev - sigma**2)),
            sigma,
        )


class ViTBlock(nn.Module):
    """DINOv2 ViT block using native fused PyTorch scaled_dot_product_attention (Metal SDPA)."""

    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ls1 = nn.Parameter(torch.ones(dim))

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=True)
        self.ls2 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, c)
        x = x + self.ls1 * self.proj(attn)
        x = x + self.ls2 * self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


def _interpolate_pos_embed(pos_embed: torch.Tensor, target_grid: int) -> torch.Tensor:
    """One-time bicubic interpolation matching facebookresearch/dinov2 (offset=0.1)."""
    cls_pos = pos_embed[:, :1, :]
    patch_pos = pos_embed[:, 1:, :]
    n_src = patch_pos.shape[1]
    src_grid = int(round(math.sqrt(n_src)))
    dim = patch_pos.shape[-1]
    if src_grid == target_grid:
        return pos_embed
    scale = (target_grid + 0.1) / src_grid
    patch_pos = patch_pos.float().reshape(1, src_grid, src_grid, dim).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, scale_factor=(scale, scale), mode="bicubic", antialias=False)
    assert patch_pos.shape[-2:] == (target_grid, target_grid), f"Unexpected grid {patch_pos.shape}"
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, dim)
    return torch.cat((cls_pos.float(), patch_pos), dim=1).to(dtype=pos_embed.dtype)


class FastDINOv2Small(nn.Module):
    """Exact DINOv2 ViT-S/14 weights running on native SDPA with pre-interpolated pos_embed."""

    def __init__(self, img_size: int = 140, pretrained: bool = True):
        super().__init__()
        assert img_size % 14 == 0, "DINOv2 ViT-S/14 requires image size divisible by 14"
        self.img_size = img_size
        self.grid_size = img_size // 14
        self.embed_dim = 384

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        self.patch_embed = nn.Conv2d(3, 384, kernel_size=14, stride=14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid_size * self.grid_size, 384))
        self.blocks = nn.ModuleList([ViTBlock(384, 6) for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)

        if pretrained:
            self._load_official_weights()

    def _load_official_weights(self) -> None:
        if DINOV2_VITS14_CACHE.exists():
            raw = torch.load(DINOV2_VITS14_CACHE, map_location="cpu", weights_only=True)
        else:
            raw = torch.hub.load_state_dict_from_url(DINOV2_VITS14_URL, map_location="cpu", weights_only=True)

        mapped = {
            "patch_embed.weight": raw["patch_embed.proj.weight"],
            "patch_embed.bias": raw["patch_embed.proj.bias"],
            "cls_token": raw["cls_token"],
            "pos_embed": _interpolate_pos_embed(raw["pos_embed"], self.grid_size),
            "norm.weight": raw["norm.weight"],
            "norm.bias": raw["norm.bias"],
        }
        for i in range(12):
            src = f"blocks.{i}."
            dst = f"blocks.{i}."
            mapped[dst + "norm1.weight"] = raw[src + "norm1.weight"]
            mapped[dst + "norm1.bias"] = raw[src + "norm1.bias"]
            mapped[dst + "qkv.weight"] = raw[src + "attn.qkv.weight"]
            mapped[dst + "qkv.bias"] = raw[src + "attn.qkv.bias"]
            mapped[dst + "proj.weight"] = raw[src + "attn.proj.weight"]
            mapped[dst + "proj.bias"] = raw[src + "attn.proj.bias"]
            mapped[dst + "ls1"] = raw[src + "ls1.gamma"]
            mapped[dst + "norm2.weight"] = raw[src + "norm2.weight"]
            mapped[dst + "norm2.bias"] = raw[src + "norm2.bias"]
            mapped[dst + "fc1.weight"] = raw[src + "mlp.fc1.weight"]
            mapped[dst + "fc1.bias"] = raw[src + "mlp.fc1.bias"]
            mapped[dst + "fc2.weight"] = raw[src + "mlp.fc2.weight"]
            mapped[dst + "fc2.bias"] = raw[src + "mlp.fc2.bias"]
            mapped[dst + "ls2"] = raw[src + "ls2.gamma"]
        self.load_state_dict(mapped, strict=True)

    @torch.inference_mode()
    def forward_patches(self, images_bhwc_u8: torch.Tensor) -> torch.Tensor:
        x = images_bhwc_u8.permute(0, 3, 1, 2).to(dtype=self.mean.dtype) / 255.0
        x = (x - self.mean) / self.std
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        x = torch.cat((cls, tokens), dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 1:, :].transpose(1, 2).reshape(
            x.shape[0], self.embed_dim, self.grid_size, self.grid_size
        ).contiguous()


class FrozenDINOv2Small(nn.Module):
    """Frozen pretrained DINOv2 ViT-S/14 returning [N, 384, 10, 10] spatial patches."""

    def __init__(self, img_size: int = 140, pretrained: bool = True, use_hub: bool = False):
        super().__init__()
        assert img_size % 14 == 0
        self.img_size = img_size
        self.grid_size = img_size // 14
        self.embed_dim = 384
        self.use_hub = use_hub

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        if use_hub:
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        else:
            self.backbone = FastDINOv2Small(img_size=img_size, pretrained=pretrained)

        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.backbone.eval()
        return self

    @torch.inference_mode()
    def encode_views(self, images_bhwc_u8: torch.Tensor) -> torch.Tensor:
        if hasattr(self.backbone, "forward_patches"):
            return self.backbone.forward_patches(images_bhwc_u8)
        x = images_bhwc_u8.permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        x = (x - self.mean) / self.std
        tokens = self.backbone.forward_features(x)["x_norm_patchtokens"]
        n, _, c = tokens.shape
        return tokens.transpose(1, 2).reshape(n, c, self.grid_size, self.grid_size).contiguous()


class SpatialHead(nn.Module):
    """Decision 1.2A: Conv2d spatial bottleneck preserving 10x10 (x, y) patch geometry."""

    def __init__(self, grid_size: int = 10, in_channels: int = 384 * 2):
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

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        b, v, c, h, w = patches.shape
        x = patches.reshape(b, v * c, h, w)
        return self.proj(self.conv(x).flatten(1))


class LivePolicy(nn.Module):
    """Trainable SpatialHead + Stanford 3x512 Denoiser + Decision 1.3B locked normalization."""

    def __init__(self, grid_size: int = 10):
        super().__init__()
        self.spatial_head = SpatialHead(grid_size=grid_size)
        self.denoiser = Denoiser()
        self.coefficients = list(schedule())

        t = np.arange(1, 11)
        alpha = np.cumprod(np.exp(-0.1 / 10 - 0.5 * 9.9 * (2 * t - 1) / 100))
        self.register_buffer("sqrt_alpha", torch.tensor(np.sqrt(alpha), dtype=torch.float32))
        self.register_buffer("sqrt_one_minus_alpha", torch.tensor(np.sqrt(1.0 - alpha), dtype=torch.float32))
        self.register_buffer("times", torch.arange(9, -1, -1, dtype=torch.float32)[:, None, None].repeat(1, 8, 1))

        # Decision 1.3B: Unlocked until first N=2 successful episodes lock mean/std permanently
        self.register_buffer("stats_locked", torch.tensor(False))
        self.register_buffer("q_mean", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("q_std", torch.ones(6, dtype=torch.float32))
        self.register_buffer("a_mean", torch.zeros(6, dtype=torch.float32))
        self.register_buffer("a_std", torch.ones(6, dtype=torch.float32))

    def lock_normalization(self, states: np.ndarray, actions: np.ndarray, min_std: float = 1e-2) -> None:
        """Freeze per-joint mean/std permanently after initial N=2 successful human episodes."""
        if bool(self.stats_locked.item()):
            raise RuntimeError("Normalization stats are already locked for this run")
        device = self.q_mean.device
        self.q_mean.copy_(torch.as_tensor(states.mean(axis=0), dtype=torch.float32, device=device))
        self.q_std.copy_(torch.as_tensor(np.clip(states.std(axis=0), min_std, None), dtype=torch.float32, device=device))
        self.a_mean.copy_(torch.as_tensor(actions.mean(axis=0), dtype=torch.float32, device=device))
        self.a_std.copy_(torch.as_tensor(np.clip(actions.std(axis=0), min_std, None), dtype=torch.float32, device=device))
        self.stats_locked.fill_(True)

    @torch.inference_mode()
    def predict_chunks(
        self,
        patches: torch.Tensor,   # (1, 2, 384, 10, 10)
        joints: torch.Tensor,    # (1, 6) raw follower joints
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = patches.device
        if noise is None:
            noise = torch.randn(11, 8, 30, device=device, dtype=torch.float32)
        z = self.spatial_head(patches.float())
        q = (joints.float() - self.q_mean) / self.q_std
        obs = torch.cat((z, q), dim=1).expand(8, -1)
        x = noise[0]
        for i, (signal, scale, prev, direction, sigma) in enumerate(self.coefficients):
            eps = self.denoiser(obs, x, self.times[i])
            clean = ((x - scale * eps) / signal).clamp(-8.0, 8.0)
            if sigma:
                eps = (x - signal * clean) / scale
                x = prev * clean + direction * eps + sigma * noise[i + 1]
        return clean.view(8, 5, 6) * self.a_std + self.a_mean

    def ddpm_loss(
        self,
        patches: torch.Tensor,
        joints: torch.Tensor,
        target_chunks: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b = patches.shape[0]
        device = patches.device
        z = self.spatial_head(patches.float())
        q = (joints.float() - self.q_mean) / self.q_std
        obs = torch.cat((z, q), dim=1)

        a_norm = ((target_chunks.float() - self.a_mean) / self.a_std).reshape(b, 30)
        levels = torch.randint(0, 10, (b,), device=device)
        eps = torch.randn_like(a_norm)
        noisy = self.sqrt_alpha[levels, None] * a_norm + self.sqrt_one_minus_alpha[levels, None] * eps
        pred_eps = self.denoiser(obs, noisy, levels[:, None].float())

        m30 = mask.float().unsqueeze(-1).expand(b, 5, 6).reshape(b, 30)
        sq_err = ((eps - pred_eps) ** 2) * m30
        return sq_err.sum() / m30.sum().clamp(min=1.0)
