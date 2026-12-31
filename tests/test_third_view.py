#!/usr/bin/env python3
"""A third camera's frames are saved per tick as `third`, apart from the pair the network sees; without one, nothing changes."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.buffer import EpisodeArchiver
from live_imitation.session_io import EpisodeRecorder


def record(with_third: bool, ticks: int = 7):
    rec = EpisodeRecorder()
    for t in range(ticks):
        pair = np.full((2, 140, 140, 3), t, np.uint8)
        third = np.full((140, 140, 3), 100 + t, np.uint8) if with_third else None
        rec.add(pair, np.zeros(6, np.float32), np.zeros(6, np.float32), 1, float(t),
                np.zeros(6, np.float32), np.zeros(6, np.float32), third=third)
    return rec.finish(1, 1)


with tempfile.TemporaryDirectory() as tmp:
    arch = EpisodeArchiver(Path(tmp))
    arch.start()
    ep = record(True)
    assert ep.third.shape == (7, 140, 140, 3) and ep.images.shape == (7, 2, 140, 140, 3)
    arch.submit(ep)
    plain = record(False)
    assert plain.third is None
    plain.episode_id = 2
    arch.submit(plain)
    arch.close()
    assert not arch.errors, arch.errors
    a = np.load(Path(tmp) / "ep_0001_y1.npz")
    assert a["third"].shape == (7, 140, 140, 3) and a["third"][3, 0, 0, 0] == 103   # tick 3's own frame
    assert a["images"].shape == (7, 2, 140, 140, 3)                                # the network's pair is untouched
    assert "third" not in np.load(Path(tmp) / "ep_0002_y1.npz").files
print("ok: third view saved per tick, absent without a third camera")
