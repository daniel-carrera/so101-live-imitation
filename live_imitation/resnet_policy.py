"""The paper's vision network on our policy: a ResNet-34 trained from scratch in place of frozen DINOv2 + head.

Follows learner/networks.py of github.com/Aneeshers/live-imitation (read 2026-12-19):
  cameras stacked by channel -> conv 7x7 stride 2 (no norm) -> max-pool 3x3 stride 2 -> pre-activation basic blocks
  in stages (3, 4, 6, 3) of width 64/128/256/512, GroupNorm with 4 groups, ReLU -> final GroupNorm + ReLU ->
  FLATTEN (no average pool) -> Linear 512 -> LayerNorm -> tanh.
Colour jitter per example and per camera, training only: brightness, contrast, saturation 0.2 and hue 0.02.

Everything after the 512 numbers (the planner, the curve-shaped output, the scaling lock, the loss) is LivePolicy's,
unchanged, so vision is the only thing that differs from the network the rig runs today.

Known differences from the paper's code: PyTorch pads the stride-2 convolutions evenly (JAX pads one more on the
right), and our frames are recorded at 140x140 and resized to 128x128 here.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from live_imitation.model import LivePolicy

RESNET34 = dict(stages=(3, 4, 6, 3), widths=(64, 128, 256, 512), img_size=128, cameras=2)
TINY = dict(stages=(1, 1, 1, 1), widths=(8, 16, 16, 32), img_size=64, cameras=2)   # for tests and rehearsals on the CPU
ARCHS = {"resnet34": RESNET34, "tiny": TINY}
JITTER = dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
_GRAY = (0.299, 0.587, 0.114)


def colour_jitter(x: torch.Tensor, brightness: float, contrast: float, saturation: float, hue: float) -> torch.Tensor:
    """x (n, 3, h, w) in [0, 1]; every image gets its own random draw for each of the four steps."""
    n = x.shape[0]

    def draw(width: float) -> torch.Tensor:
        return 1.0 + (torch.rand(n, 1, 1, 1, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * width

    w = torch.tensor(_GRAY, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x * draw(brightness)).clamp(0, 1)
    mean = (x * w).sum(1, keepdim=True).mean((2, 3), keepdim=True)
    x = ((x - mean) * draw(contrast) + mean).clamp(0, 1)
    gray = (x * w).sum(1, keepdim=True)
    x = (gray + (x - gray) * draw(saturation)).clamp(0, 1)
    # Hue: turn the two colour axes of YIQ by a small angle.
    theta = (torch.rand(n, device=x.device, dtype=x.dtype) * 2.0 - 1.0) * hue * 2.0 * math.pi
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device, dtype=x.dtype)
    rot = torch.zeros(n, 3, 3, device=x.device, dtype=x.dtype)
    rot[:, 0, 0] = 1.0
    rot[:, 1, 1] = rot[:, 2, 2] = theta.cos()
    rot[:, 1, 2] = -theta.sin()
    rot[:, 2, 1] = theta.sin()
    m = torch.linalg.inv(to_yiq) @ rot @ to_yiq                       # (n, 3, 3)
    return torch.einsum("nij,njhw->nihw", m, x).clamp(0, 1)


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, groups: int):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin, eps=1e-6)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n2 = nn.GroupNorm(groups, cout, eps=1e-6)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.short = nn.Conv2d(cin, cout, 1, stride, bias=False) if (stride != 1 or cin != cout) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c1(F.relu(self.n1(x)))
        y = self.c2(F.relu(self.n2(y)))
        return (x if self.short is None else self.short(x)) + y


class ResNetEncoder(nn.Module):
    """Frames (b, cameras, h, w, 3) with values 0..255 -> 512 numbers in [-1, 1]."""

    def __init__(self, stages=(3, 4, 6, 3), widths=(64, 128, 256, 512), img_size: int = 128, cameras: int = 2,
                 groups: int = 4, jitter: dict | None = None):
        super().__init__()
        self.img_size, self.cameras = int(img_size), int(cameras)
        self.jitter = dict(JITTER if jitter is None else jitter)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.stem = nn.Conv2d(3 * cameras, widths[0], 7, 2, 3, bias=False)
        blocks, cin = [], widths[0]
        for s, (count, width) in enumerate(zip(stages, widths)):
            for i in range(count):
                blocks.append(_Block(cin, width, 2 if (i == 0 and s > 0) else 1, groups))
                cin = width
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(groups, cin, eps=1e-6)
        side = math.ceil(img_size / 2 ** (len(stages) + 1))
        self.proj = nn.Sequential(nn.Linear(cin * side * side, 512), nn.LayerNorm(512, eps=1e-6), nn.Tanh())

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        b, v, h, w, _ = frames.shape
        x = frames.reshape(b * v, h, w, 3).permute(0, 3, 1, 2).float() / 255.0
        if h != self.img_size or w != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", antialias=True, align_corners=False)
        if self.training and any(self.jitter.values()):
            x = colour_jitter(x, **self.jitter)
        x = ((x - self.mean) / self.std).reshape(b, v * 3, self.img_size, self.img_size)
        x = x.contiguous(memory_format=torch.channels_last)
        x = F.max_pool2d(self.stem(x), 3, 2, 1)
        x = F.relu(self.norm(self.blocks(x)))
        return self.proj(x.flatten(1))


class ResNetPolicy(LivePolicy):
    """LivePolicy with the vision part swapped: `spatial_head` now takes raw frames instead of DINOv2 patches.

    predict_chunks(frames (1, 2, h, w, 3) uint8, joints (1, 6)) and ddpm_loss(frames, joints, chunks, mask) are
    LivePolicy's own code: both pass their first argument straight to `spatial_head`.
    """

    def __init__(self, arch: str = "resnet34"):
        super().__init__(grid_size=10)
        self.arch = arch
        self.spatial_head = ResNetEncoder(**ARCHS[arch])
