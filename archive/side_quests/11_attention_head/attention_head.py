"""A candidate head: a few learned queries read the patches by attention, in place of flatten + one big linear layer.
Not used by the live code. `python attention_head.py` prints its size and checks its shapes on the CPU."""
import torch
import torch.nn as nn


class AttentionHead(nn.Module):
    """(b, 2 views, 384, 10, 10) patches -> (b, 512), the same in and out as SpatialHead.

    Each of the 200 patches (2 cameras x 100) becomes a token of `dim` numbers and gets a learned tag saying
    which camera and which grid cell it is. `queries` learned questions each look over all 200 tokens and take a
    weighted mix of them. The tag travels with the token, so WHERE the attended patch is ends up in the answer.
    """

    def __init__(self, grid_size: int = 10, views: int = 2, in_dim: int = 384, dim: int = 128, queries: int = 4, heads: int = 4):
        super().__init__()
        n = views * grid_size * grid_size
        self.embed = nn.Linear(in_dim, dim)                       # per patch: 384 -> dim
        self.where = nn.Parameter(torch.zeros(1, n, dim))         # which camera + which cell, learned
        nn.init.normal_(self.where, std=0.02)
        self.norm_tokens = nn.LayerNorm(dim, eps=1e-6)
        self.queries = nn.Parameter(torch.randn(1, queries, dim) * 0.02)
        self.attend = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mix = nn.Sequential(nn.LayerNorm(dim, eps=1e-6), nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))
        self.out = nn.Sequential(nn.LayerNorm(queries * dim, eps=1e-6), nn.Tanh())   # same range as SpatialHead's output
        assert queries * dim == 512, "the planner takes 512 numbers"

    def forward(self, patches: torch.Tensor, return_attention: bool = False):
        b, v, c, h, w = patches.shape
        tokens = patches.reshape(b, v, c, h * w).permute(0, 1, 3, 2).reshape(b, v * h * w, c)   # (b, 200, 384)
        tokens = self.norm_tokens(self.embed(tokens) + self.where)
        q = self.queries.expand(b, -1, -1)
        got, weights = self.attend(q, tokens, tokens, need_weights=return_attention)            # (b, queries, dim)
        got = got + self.mix(got)
        z = self.out(got.flatten(1))
        return (z, weights) if return_attention else z


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from live_imitation.model import SpatialHead
    count = lambda m: sum(p.numel() for p in m.parameters())
    a, s = AttentionHead(), SpatialHead()
    x = torch.randn(3, 2, 384, 10, 10)
    z, w = a(x, return_attention=True)
    print("attention head:", count(a), "weights; current head:", count(s), "weights")
    for name, p in a.named_parameters(): print(f"   {name:28s} {p.numel():7d}")
    print("output", tuple(z.shape), "same as the current head:", tuple(s(x).shape), "| attention map per query", tuple(w.shape))
