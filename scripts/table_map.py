#!/usr/bin/env python3
"""Draw where the object started in every episode of a session, on a map of the table seen from above.

  python scripts/table_map.py results/sessions/<session> [--layout config/layouts/cube_6_3.json]

Reads the session's table_objects.jsonl (written by the live session at each episode start) and the saved
episodes, and writes table_map.png into the session folder. Each mark is one episode, at the object's
nearest-to-camera point moved back by half the object's size, which is its centre when it sits square to the grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np

from live_imitation.table_objects import ARM_ZONE_MM, EMPTY_TABLE_PICTURE, load_geometry

OUTCOME_STYLE = {  # what happened in the episode -> (marker, colour, legend text)
    "demo": ("s", "#6b7280", "your demonstration"),
    "alone": ("o", "#1a9850", "network finished alone"),
    "takeover": ("o", "#f39c12", "finished after you took over"),
    "fail": ("X", "#d73027", "marked as failed"),
    "unknown": ("o", "#9ca3af", "no saved episode"),
}


def episode_outcomes(session_dir: Path, demo_episodes: int = 2) -> dict[int, str]:
    """How each saved episode went, from its file: outcome flag and whether any tick was human-driven."""
    out = {}
    for path in sorted(session_dir.glob("ep_*_y*.npz")):
        with np.load(path) as z:
            ep, y, human = int(z["episode_id"]), int(z["outcome_y"]), z["human"]
        if y != 1:
            out[ep] = "fail"
        elif ep <= demo_episodes:
            out[ep] = "demo"
        else:
            out[ep] = "takeover" if human.any() else "alone"
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Map of where the object started in each episode of a session")
    p.add_argument("session", type=Path)
    p.add_argument("--layout", type=Path, default=None, help="a layout file, to draw its spots")
    p.add_argument("--object", default=None, help="which object to plot (default: the layout's, else 'orange')")
    args = p.parse_args()

    log = args.session / "table_objects.jsonl"
    if not log.exists():
        print(f"No table_objects.jsonl in {args.session}: the session recorded no table positions.")
        return 1
    layout = json.loads(args.layout.read_text()) if args.layout else None
    label = args.object or (layout["object"] if layout else "orange")
    half = (layout["object_size_mm"] if layout else 30) / 2
    outcomes = episode_outcomes(args.session)
    grid = load_geometry()["grid"]
    width, height, cell = grid["cols"] * grid["cell_mm"], grid["rows"] * grid["cell_mm"], grid["cell_mm"]

    fig, ax = plt.subplots(figsize=(8.6, 6.4), dpi=130)
    for i in range(grid["cols"] + 1):
        ax.plot([i * cell] * 2, [0, height], color="#9aa7b0", lw=0.8)
    for j in range(grid["rows"] + 1):
        ax.plot([0, width], [j * cell] * 2, color="#9aa7b0", lw=0.8)
    for i in range(grid["cols"]):
        ax.text(i * cell + cell / 2, height + 8, "ABCDEFGH"[i], ha="center", color="#55606a")
    for j in range(grid["rows"]):
        ax.text(-9, j * cell + cell / 2, str(j + 1), va="center", ha="right", color="#55606a")
    ax.add_patch(mp.Rectangle((ARM_ZONE_MM[0], -60), ARM_ZONE_MM[1] - ARM_ZONE_MM[0], 40, fc="#e9ecef", ec="#aab2b9", ls="--"))
    ax.text((ARM_ZONE_MM[0] + ARM_ZONE_MM[1]) / 2, -40, "arm rests here", ha="center", va="center", color="#55606a", fontsize=9)

    fixed = EMPTY_TABLE_PICTURE.with_name("fixed_objects.json")
    if fixed.exists():
        for name, item in json.loads(fixed.read_text()).items():
            if isinstance(item, dict) and "near_mm" in item:
                w, h = item["size_mm"]
                ax.add_patch(mp.Rectangle((item["centre_mm"][0] - w / 2, item["near_mm"][1]), w, h, fc="#2f3437", alpha=0.8))
                ax.text(item["centre_mm"][0], item["near_mm"][1] + h / 2, name, color="white", ha="center", va="center")
    if layout:
        for spot in layout["spots"]:
            x, y = spot["centre_mm"]
            test = spot["role"] == "test"
            ax.add_patch(mp.Rectangle((x - half, y - half), 2 * half, 2 * half, fc="none", ec="#1f6fb2" if test else "#8f3d14",
                                      lw=1.6, ls="--" if test else "-"))
            ax.text(x - half, y + half + 2, spot["name"] + (" test" if test else ""), fontsize=7, color="#1f6fb2" if test else "#8f3d14")

    seen, missing = set(), []
    for line in log.read_text().splitlines():
        entry = json.loads(line)
        ep = entry["episode_id"]
        obj = next((o for o in entry["objects"] if o["label"] == label), None)
        if obj is None:
            missing.append(ep)
            continue
        kind = outcomes.get(ep, "unknown")
        marker, colour, _ = OUTCOME_STYLE[kind]
        x, y = obj["near_mm"][0], obj["near_mm"][1] + half
        ax.plot(x, y, marker, color=colour, ms=9, mec="black", mew=0.6, zorder=3)
        ax.text(x + 5, y + 4, str(ep), fontsize=8, zorder=4)
        seen.add(kind)
    for kind in OUTCOME_STYLE:
        if kind in seen:
            marker, colour, text = OUTCOME_STYLE[kind]
            ax.plot([], [], marker, color=colour, ms=9, mec="black", mew=0.6, label=text)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    ax.set_xlim(-140, width + 40)
    ax.set_ylim(-70, height + 30)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{args.session.name}: where the {label} object started, by episode number (table from above, mm)", fontsize=10)
    out = args.session / "table_map.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"Map: {out}")
    if missing:
        print(f"No '{label}' object found at the start of episodes: {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
