#!/usr/bin/env python3
"""The head can learn at its own rate (head_lr_scale), and a network saved before that setting still loads."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from live_imitation.buffer import CachedPatchBuffer
from live_imitation.model import FrozenDINOv2Small
from live_imitation.trainer import CooperativeMPSTrainer


def make(scale: float) -> CooperativeMPSTrainer:
    device = torch.device("cpu")
    encoder = FrozenDINOv2Small(img_size=140, pretrained=False).to(device).eval()
    buffer = CachedPatchBuffer(capacity=64, device=device)
    return CooperativeMPSTrainer(encoder=encoder, buffer=buffer, device=device, lr=3e-4, head_lr_scale=scale)


def main() -> int:
    t = make(0.1)
    head, planner = t.optimizer.param_groups
    assert abs(head["lr"] - 3e-5) < 1e-12 and abs(planner["lr"] - 3e-4) < 1e-12
    n_head = sum(p.numel() for p in t.train_policy.spatial_head.parameters())
    assert sum(p.numel() for p in head["params"]) == n_head
    assert sum(p.numel() for p in planner["params"]) == sum(p.numel() for p in t.train_policy.parameters()) - n_head
    print("ok  the head's group runs at lr x 0.1, the planner's at lr, and between them they hold every trainable weight")

    same = make(1.0)
    assert {g["lr"] for g in same.optimizer.param_groups} == {3e-4}
    print("ok  at the default (1.0) both groups run at the same rate, as before")

    with tempfile.TemporaryDirectory() as d:
        t.save_checkpoint(Path(d))
        ck = torch.load(Path(d) / "policy.pt")
        assert ck["head_lr_scale"] == 0.1
        make(0.1).load_checkpoint(Path(d))
        # A network saved before this setting has one optimizer group: it must still load.
        old = torch.optim.Adam(t.train_policy.parameters(), lr=3e-4)
        ck["optimizer_state_dict"] = old.state_dict()
        torch.save(ck, Path(d) / "policy.pt")
        fresh = make(1.0)
        fresh.load_checkpoint(Path(d))
        for a, b in zip(fresh.train_policy.parameters(), t.train_policy.parameters()):
            assert torch.equal(a, b)
    print("ok  the setting is saved with the network, and a network saved before it still loads")
    print("head learning-rate tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
