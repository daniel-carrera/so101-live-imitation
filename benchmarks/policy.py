"""Inference-only PyTorch port of Aneeshers/live-imitation learner/{networks,policy}.py.

Two RGB views, six SO-101 values. Random weights for timing only. No hardware interface.
"""
import math

import numpy as np
import torch
from torch import nn


class ImageBlock(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        down = incoming != outgoing
        self.shortcut = nn.Conv2d(incoming, outgoing, 1, 2, bias=False) if down else nn.Identity()
        self.layers = nn.Sequential(
            nn.GroupNorm(4, incoming, eps=1e-6),
            nn.ReLU(),
            # Flax SAME with even-sized inputs and stride 2 pads only right and bottom.
            nn.ZeroPad2d((0, 1, 0, 1)) if down else nn.Identity(),
            nn.Conv2d(incoming, outgoing, 3, stride=2 if down else 1, padding=0 if down else 1, bias=False),
            nn.GroupNorm(4, outgoing, eps=1e-6),
            nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.layers(x) + self.shortcut(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406] * 2))
        self.register_buffer("std", torch.tensor([.229, .224, .225] * 2))
        layers = [
            nn.ZeroPad2d((2, 3, 2, 3)),
            nn.Conv2d(6, 64, 7, stride=2, bias=False),
            nn.ConstantPad2d((0, 1, 0, 1), -math.inf),
            nn.MaxPool2d(3, stride=2),
        ]
        channels = 64
        for width, depth in zip((64, 128, 256, 512), (3, 4, 6, 3)):
            for _ in range(depth):
                layers.append(ImageBlock(channels, width))
                channels = width
        self.body = nn.Sequential(*layers, nn.GroupNorm(4, 512, eps=1e-6), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(4 * 4 * 512, 512), nn.LayerNorm(512, eps=1e-6), nn.Tanh())

    def forward(self, image):
        x = (image.float() / 255 - self.mean) / self.std
        features = self.body(x.permute(0, 3, 1, 2))
        return self.head(features.permute(0, 2, 3, 1).flatten(1))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.fourier = nn.Parameter(torch.randn(1, 64) * .2)
        self.condition = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        self.input_layer = nn.Linear(30 + 512 + 6 + 256, 512)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(512, eps=1e-6), nn.Linear(512, 2048), nn.SiLU(), nn.Linear(2048, 512))
            for _ in range(3)
        ])
        self.output_layer = nn.Sequential(nn.SiLU(), nn.Linear(512, 30))

    def forward(self, observation, noisy, time):
        phase = (2 * math.pi * time) @ self.fourier
        condition = self.condition(torch.cat((phase.cos(), phase.sin()), dim=1))
        h = self.input_layer(torch.cat((noisy, observation, condition), dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.output_layer(h)


def schedule():
    """Constant DDIM coefficients, eta=1. The last iteration returns the clean estimate."""
    t = np.arange(1, 11)
    alpha = np.cumprod(np.exp(-.1 / 10 - .5 * 9.9 * (2 * t - 1) / 100))
    for i in reversed(range(10)):
        a = alpha[i]
        prev = alpha[i - 1] if i else 1.
        sigma = math.sqrt((1 - prev) / (1 - a) * (1 - a / prev))
        yield (math.sqrt(a), math.sqrt(1 - a), math.sqrt(prev), math.sqrt(max(0, 1 - prev - sigma**2)), sigma)


class Policy(nn.Module):
    def __init__(self, states, actions):
        super().__init__()
        self.encoder = Encoder()
        self.denoiser = Denoiser()
        self.coefficients = list(schedule())
        self.register_buffer("times", torch.arange(9, -1, -1, dtype=torch.float32)[:, None, None].repeat(1, 8, 1))
        for name, samples in (("q", states), ("a", actions)):
            self.register_buffer(name + "_mean", torch.from_numpy(samples.mean(0)))
            self.register_buffer(name + "_std", torch.from_numpy(samples.std(0).clip(min=1e-6)))

    def forward(self, image, joints, noise):
        z = self.encoder(image)
        q = (joints - self.q_mean) / self.q_std
        obs = torch.cat((z, q), dim=1).expand(8, -1)
        x = noise[0]
        for i, (signal, scale, prev, direction, sigma) in enumerate(self.coefficients):
            eps = self.denoiser(obs, x, self.times[i])
            clean = ((x - scale * eps) / signal).clamp(-8, 8)
            if sigma:
                eps = (x - signal * clean) / scale
                x = prev * clean + direction * eps + sigma * noise[i + 1]
        return clean.view(8, 5, 6) * self.a_std + self.a_mean
