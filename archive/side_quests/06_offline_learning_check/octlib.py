import sys; sys.path.insert(0, '.')
import numpy as np, torch, torch.nn as nn
from live_imitation.model import LivePolicy, CURVE_DIM, CURVE_ORDER
O = './archive/side_quests/06_offline_learning_check/data/'; dev = torch.device('mps')
HIST_DIM = {'none': 0, 'cmd1': 6, 'cmd5': 30, 'q1': 6}

def history(kind, h, q):
    n = len(q)
    return {'none': np.zeros((n, 0), np.float32), 'cmd1': (h['cmd'][:, :1] - q[:, None]).reshape(n, -1),
            'cmd5': (h['cmd'] - q[:, None]).reshape(n, -1), 'q1': (h['pos'][:, :1] - q[:, None]).reshape(n, -1)}[kind]

class Policy(LivePolicy):
    """LivePolicy with optional extra inputs next to the joint positions, and an optional direct mode:
    one pass that outputs the curve numbers themselves, with no noise added or removed."""
    def __init__(self, extra_dim=0, direct=False):
        super().__init__(grid_size=10); self.direct = direct
        if extra_dim: self.denoiser.input_layer = nn.Linear(CURVE_DIM + 512 + 6 + 256 + extra_dim, 512)
    def obs(self, patches, joints, x):
        return torch.cat((self.spatial_head(patches.float()), (joints.float() - self.q_mean) / self.q_std, x), dim=1)
    def loss(self, patches, joints, x, target, mask):
        b = patches.shape[0]; obs = self.obs(patches, joints, x)
        coef, cmask = self.fit_curve(target.float(), mask.float()); a_norm = ((coef - self.c_mean) / self.c_std).reshape(b, CURVE_DIM)
        m18 = cmask.unsqueeze(-1).expand(b, CURVE_ORDER, 6).reshape(b, CURVE_DIM)
        if self.direct:
            out = self.denoiser(obs, torch.zeros_like(a_norm), torch.zeros((b, 1), device=obs.device)); return (((out - a_norm) ** 2) * m18).sum() / m18.sum().clamp(min=1.0)
        levels = torch.randint(0, 10, (b,), device=patches.device); eps = torch.randn_like(a_norm)
        noisy = self.sqrt_alpha[levels, None] * a_norm + self.sqrt_one_minus_alpha[levels, None] * eps
        return ((((eps - self.denoiser(obs, noisy, levels[:, None].float())) ** 2) * m18).sum() / m18.sum().clamp(min=1.0))
    @torch.inference_mode()
    def predict(self, patches, joints, x, noise):
        """First of the 8 candidate plans, (5, 6) degrees."""
        if self.direct:
            obs = self.obs(patches, joints, x); out = self.denoiser(obs, torch.zeros((1, CURVE_DIM), device=obs.device), torch.zeros((1, 1), device=obs.device))
            return self.decode_curve(out.view(1, CURVE_ORDER, 6) * self.c_std + self.c_mean)[0]
        obs = self.obs(patches, joints, x).expand(8, -1); v = noise[0]
        for i, (signal, scale, prev, direction, sigma) in enumerate(self.coefficients):
            eps = self.denoiser(obs, v, self.times[i]); clean = ((v - scale * eps) / signal).clamp(-8.0, 8.0)
            if sigma: eps = (v - signal * clean) / scale; v = prev * clean + direction * eps + sigma * noise[i + 1]
        return self.decode_curve(clean.view(8, CURVE_ORDER, 6) * self.c_std + self.c_mean)[0]
