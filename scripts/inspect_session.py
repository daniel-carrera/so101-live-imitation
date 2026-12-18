#!/usr/bin/env python3
"""Inspect saved live-imitation sessions: smoothness, handbacks, effort peaks & frame dumps.

Examples:
    python scripts/inspect_session.py results/sessions/20261216_211549
    python scripts/inspect_session.py results/sessions/20261216_211549 --dump-peaks
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

JOINTS = ("pan", "lift", "elbow", "wflex", "wroll", "grip")


def save_frame_strip(d, ticks: list[int], out_path: Path, title: str) -> None:
    tiles = []
    q, a, h = d["states"], d["actions"], d["human"]
    has_load = "loads_pct" in d
    for t in ticks:
        pair = d["images"][t]  # (2, 140, 140, 3) RGB
        f_bgr = cv2.resize(cv2.cvtColor(pair[0], cv2.COLOR_RGB2BGR), (280, 280), interpolation=cv2.INTER_LINEAR)
        w_bgr = cv2.resize(cv2.cvtColor(pair[1], cv2.COLOR_RGB2BGR), (280, 280), interpolation=cv2.INTER_LINEAR)
        col = np.vstack((f_bgr, w_bgr))
        err = np.abs(a[t, :5] - q[t, :5])
        j_err = int(err.argmax())
        lbl1 = f"t={t} {'HUM' if h[t] else 'AUT'} err={err[j_err]:.1f} ({JOINTS[j_err]})"
        lbl2 = ""
        if has_load and np.isfinite(d["loads_pct"][t, :5]).any():
            ld = np.abs(d["loads_pct"][t, :5])
            jl = int(np.nanargmax(ld))
            lbl2 = f"load={ld[jl]:.0f}% ({JOINTS[jl]}) I={d['currents_ma'][t, jl]:.0f}mA"
        hdr = np.full((42, col.shape[1], 3), (22, 22, 26), dtype=np.uint8)
        cv2.putText(hdr, lbl1, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        if lbl2:
            cv2.putText(hdr, lbl2, (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (140, 215, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack((hdr, col)))
    strip = np.hstack(tiles)
    top = np.full((30, strip.shape[1], 3), (15, 15, 18), dtype=np.uint8)
    cv2.putText(top, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 130), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack((top, strip)))


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze smoothness, handbacks, and force/stall peaks in a session")
    p.add_argument("session_dir", type=Path)
    p.add_argument("--err-thresh", type=float, default=10.0, help="Arm |cmd - q| deg threshold to flag")
    p.add_argument("--load-thresh", type=float, default=60.0, help="Arm |Present_Load| % threshold to flag")
    p.add_argument("--dump-peaks", action="store_true", help="Save side-by-side PNG strips for peak stall/load events")
    args = p.parse_args()

    out_dir = args.session_dir / "inspect"
    for ep_path in sorted(args.session_dir.glob("ep_*.npz")):
        d = np.load(ep_path)
        ep_id, y = int(d["episode_id"]), int(d["outcome_y"])
        q, a, h = d["states"], d["actions"], d["human"]
        diff_a = np.diff(a, axis=0)
        da = np.abs(diff_a)
        h0 = (h[1:] == 0) & (h[:-1] == 0)
        h1 = (h[1:] == 1) & (h[:-1] == 1)
        rev_h0 = ((diff_a[1:] * diff_a[:-1]) < -0.5) & (h[2:] == 0)[:, None] & (h[1:-1] == 0)[:, None] & (h[:-2] == 0)[:, None]
        arm_err = np.abs(a[:, :5] - q[:, :5])
        hb = np.flatnonzero((h[:-1] == 1) & (h[1:] == 0))
        hb_max = max((float(da[i : min(len(da), i + 4)].max()) for i in hb), default=0.0)

        load_info = ""
        if "loads_pct" in d and np.isfinite(d["loads_pct"][:, :5]).any():
            ld = np.abs(d["loads_pct"][:, :5])
            cur = d["currents_ma"][:, :5]
            load_info = f" | max_load={np.nanmax(ld):4.0f}% max_I={np.nanmax(cur):4.0f}mA"

        auto_str = (
            f"AUTO |da| med={np.median(da[h0].max(1)):4.2f} p95={np.percentile(da[h0].max(1),95):4.2f} rev={rev_h0.sum():3d}"
            if h0.any()
            else "AUTO none"
        )
        print(
            f"Ep {ep_id:02d} (y={y}, T={len(q):4d}, h1={h.sum():4d}): {auto_str} | "
            f"hb_max={hb_max:4.1f}° | max_err={arm_err.max():4.1f}°{load_info}"
        )

        # Flag sustained high tracking-error or high-load events (arm joints 0..4)
        flag_mask = arm_err.max(axis=1) >= args.err_thresh
        if "loads_pct" in d and np.isfinite(d["loads_pct"][:, :5]).any():
            flag_mask |= np.nanmax(np.abs(d["loads_pct"][:, :5]), axis=1) >= args.load_thresh
        flagged = np.flatnonzero(flag_mask)
        if len(flagged):
            splits = np.where(np.diff(flagged) > 3)[0] + 1
            for grp in np.split(flagged, splits):
                if len(grp) < 4:  # >= 0.20s sustained
                    continue
                peak_t = int(grp[arm_err[grp].max(axis=1).argmax()])
                j = int(arm_err[peak_t].argmax())
                extra = ""
                if "loads_pct" in d and np.isfinite(d["loads_pct"][peak_t, j]):
                    extra = f" load={abs(d['loads_pct'][peak_t, j]):.0f}% I={d['currents_ma'][peak_t, j]:.0f}mA"
                print(
                    f"   [PEAK] t={grp[0]:4d}..{grp[-1]:4d} ({len(grp)*0.05:.2f}s) "
                    f"{'HUMAN' if h[peak_t] else 'AUTO '} err={arm_err[peak_t,j]:4.1f}° ({JOINTS[j]}){extra}"
                )
                if args.dump_peaks:
                    t_list = sorted({max(0, peak_t - 4), peak_t, min(len(q) - 1, peak_t + 4)})
                    out_png = out_dir / f"ep{ep_id:02d}_t{peak_t:04d}.png"
                    save_frame_strip(d, t_list, out_png, f"Ep {ep_id:02d} (y={y}) Peak at t={peak_t} ({JOINTS[j]})")
                    print(f"          saved frame strip -> {out_png}")


if __name__ == "__main__":
    main()
