#!/usr/bin/env python3
"""Try the review window on a recorded episode: replay it and mark the stretches worth learning from.

    python scripts/review_episode.py results/sessions/<session>/ep_0007_y1.npz

Changes nothing: it prints what you marked. Add --save to write the marks next to the episode
(<episode>.learn.npy), where nothing reads them yet.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_imitation.buffer import APPROVED, training_ticks  # noqa: E402
from live_imitation.grasp import find_holds  # noqa: E402
from live_imitation.trimmer import review_here, stretches  # noqa: E402


def holding_flags(z) -> np.ndarray | None:
    if "loads_pct" not in z.files:
        return None
    flags = np.zeros(len(z["human"]), dtype=np.uint8)
    for hold in find_holds(z["states"][:, 5], z["actions"][:, 5], z["loads_pct"][:, 5]):
        flags[int(hold.start_s * 20):int(hold.end_s * 20)] = 1
    return flags


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episode", type=Path)
    p.add_argument("--save", action="store_true", help="write the marks to <episode>.learn.npy")
    args = p.parse_args()

    z = np.load(args.episode)
    human, outcome = z["human"], int(z["outcome_y"])
    keep = z["keep"] if "keep" in z.files else None
    start = training_ticks(human, keep, outcome, APPROVED)       # what would be learned from with no review
    label = f"{args.episode.parent.name} ep {int(z['episode_id'])} ({'success' if outcome else 'failed'})"
    learn, seconds = review_here(z["images"], human, start, holding_flags(z), label)

    print(f"Review took {seconds} s.")
    print(f"Learn from {learn.sum() / 20:.1f} s of {len(learn) / 20:.1f} s ({int((learn & (1 - human)).sum()) / 20:.1f} s of it the network's driving).")
    for first, last in stretches(learn):
        print(f"  {first / 20:5.1f} s to {(last + 1) / 20:5.1f} s")
    if args.save:
        out = args.episode.with_suffix(".learn.npy")
        np.save(out, learn)
        print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
