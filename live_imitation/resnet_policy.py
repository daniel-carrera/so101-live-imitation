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

from live_imitation.model import Denoiser, LivePolicy

RESNET34 = dict(stages=(3, 4, 6, 3), widths=(64, 128, 256, 512), img_size=128, cameras=2)
TINY = dict(stages=(1, 1, 1, 1), widths=(8, 16, 16, 32), img_size=64, cameras=2)   # for tests and rehearsals on the CPU
# "paper*": the paper's whole policy (PaperPolicy below), with JAX's padding in the vision network.
ARCHS = {"resnet34": RESNET34, "tiny": TINY,
         "paper34": dict(RESNET34, jax_padding=True), "paper_tiny": dict(TINY, jax_padding=True)}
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
    def __init__(self, cin: int, cout: int, stride: int, groups: int, jax_padding: bool = False):
        super().__init__()
        self.pad_right = bool(jax_padding and stride == 2)   # JAX "SAME" at stride 2: nothing on the left, one on the right
        self.n1 = nn.GroupNorm(groups, cin, eps=1e-6)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 0 if self.pad_right else 1, bias=False)
        self.n2 = nn.GroupNorm(groups, cout, eps=1e-6)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.short = nn.Conv2d(cin, cout, 1, stride, bias=False) if (stride != 1 or cin != cout) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.n1(x))
        y = self.c1(F.pad(y, (0, 1, 0, 1)) if self.pad_right else y)
        y = self.c2(F.relu(self.n2(y)))
        return (x if self.short is None else self.short(x)) + y


class ResNetEncoder(nn.Module):
    """Frames (b, cameras, h, w, 3) with values 0..255 -> 512 numbers in [-1, 1]."""

    def __init__(self, stages=(3, 4, 6, 3), widths=(64, 128, 256, 512), img_size: int = 128, cameras: int = 2,
                 groups: int = 4, jitter: dict | None = None, jax_padding: bool = False):
        super().__init__()
        self.img_size, self.cameras, self.jax_padding = int(img_size), int(cameras), bool(jax_padding)
        self.jitter = dict(JITTER if jitter is None else jitter)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.stem = nn.Conv2d(3 * cameras, widths[0], 7, 2, 0 if jax_padding else 3, bias=False)
        blocks, cin = [], widths[0]
        for s, (count, width) in enumerate(zip(stages, widths)):
            for i in range(count):
                blocks.append(_Block(cin, width, 2 if (i == 0 and s > 0) else 1, groups, jax_padding))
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
        if self.jax_padding:      # JAX "SAME": 7x7 stride 2 pads 2 left / 3 right; the pool pads one on the right
            x = F.max_pool2d(F.pad(self.stem(F.pad(x, (2, 3, 2, 3))), (0, 1, 0, 1), value=float("-inf")), 3, 2, 0)
        else:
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


ARM_STD_FLOOR_DEG = math.degrees(0.1)   # the paper floors each joint's scaling at 0.1 rad


def _flax_init(policy: nn.Module) -> None:
    """Starting weights as the paper's library (Flax) draws them: truncated normal with variance 1/fan_in for every
    convolution and linear layer, zero biases, and Xavier-uniform on the planner layers the paper names."""
    for m in policy.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            std = math.sqrt(1.0 / m.weight[0].numel())
            nn.init.trunc_normal_(m.weight, std=std / 0.87962566, a=-2 * std / 0.87962566, b=2 * std / 0.87962566)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    d = policy.denoiser
    for layer in (d.condition[0], d.condition[2], d.input_layer, d.output_layer[-1]):
        nn.init.xavier_uniform_(layer.weight)


class PaperPolicy(ResNetPolicy):
    """The paper's policy, part for part (learner/policy.py and learner/networks.py of their code, read 2026-12-20).

    What differs from ResNetPolicy:
      - the planner denoises the 5 next joint targets themselves (30 numbers, each scaled by that joint's mean/std),
        not our 18 curve numbers;
      - the loss is averaged per example over its valid slots, then over the batch;
      - the scaling is the mean/std of the person's joint positions and commands, floored at 0.1 rad per arm joint;
      - JAX's padding and Flax's starting weights; trained in full precision (`full_precision`).
    The network, the 10 noise levels, the sampler and its +/-8 clip are LivePolicy's, which already follow the paper.

    Planning: this returns the raw sampled targets. The paper's smoothing (a quadratic that starts at the last
    command), limits and choice of candidate are applied by PaperChunkExecutor (live_imitation/paper_executor.py).
    `smooth = True` instead fits each chunk to our own quadratic (start free), as ChunkExecutor expects.
    """

    full_precision = True
    smooth = False

    def __init__(self, arch: str = "paper34"):
        super().__init__(arch)
        self.denoiser = Denoiser(chunk_dim=30)
        _flax_init(self)

    def lock_normalization(self, states, chunks, masks=None, min_std: float = 1e-2) -> None:
        if bool(self.stats_locked.item()):
            raise RuntimeError("Normalization stats are already locked for this run")
        q = torch.as_tensor(states, dtype=torch.float64)
        a = torch.as_tensor(chunks, dtype=torch.float64)
        a = a[:, 0] if a.ndim == 3 else a                      # the command of each of the person's ticks
        floor = torch.tensor([ARM_STD_FLOOR_DEG] * 5 + [min_std], dtype=torch.float64)
        for mean, std, x in ((self.q_mean, self.q_std, q), (self.a_mean, self.a_std, a)):
            mean.copy_(x.mean(0).float())
            std.copy_(torch.maximum(x.std(0, unbiased=False), floor).float())
        self.stats_locked.fill_(True)

    def ddpm_loss(self, frames, joints, target_chunks, mask) -> torch.Tensor:
        b = frames.shape[0]
        obs = torch.cat((self.spatial_head(frames), (joints.float() - self.q_mean) / self.q_std), dim=1)
        a = (target_chunks.float() - self.a_mean) / self.a_std                       # (b, 5, 6)
        levels = torch.randint(0, 10, (b,), device=a.device)
        eps = torch.randn_like(a)
        noisy = self.sqrt_alpha[levels, None, None] * a + self.sqrt_one_minus_alpha[levels, None, None] * eps
        pred = self.denoiser(obs, noisy.reshape(b, 30), levels[:, None].float()).view(b, 5, 6)
        valid = mask.float()[:, :, None]
        per_example = ((pred.float() - eps) ** 2 * valid).sum((1, 2)) / (valid.sum((1, 2)) * 6).clamp(min=1.0) * 30
        return per_example.mean()

    @torch.inference_mode()
    def predict_chunks(self, frames, joints, noise=None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(11, 8, 30, device=frames.device, dtype=torch.float32)
        obs = torch.cat((self.spatial_head(frames), (joints.float() - self.q_mean) / self.q_std), dim=1).expand(8, -1)
        x = noise[0]
        for i, (signal, scale, prev, direction, sigma) in enumerate(self.coefficients):
            eps = self.denoiser(obs, x, self.times[i])
            clean = ((x - scale * eps) / signal).clamp(-8.0, 8.0)
            if sigma:
                eps = (x - signal * clean) / scale
                x = prev * clean + direction * eps + sigma * noise[i + 1]
        chunks = clean.view(8, 5, 6) * self.a_std + self.a_mean                      # (8, 5, 6) degrees, raw targets
        if not self.smooth:
            return chunks
        return self.decode_curve(torch.matmul(self.curve_fits[4], chunks))           # each fitted to start/speed/bend


def make_policy(arch: str) -> ResNetPolicy:
    """"paper34" / "paper_tiny": the paper's whole policy. "resnet34" / "tiny": the paper's vision on our planner."""
    return PaperPolicy(arch) if arch.startswith("paper") else ResNetPolicy(arch)
