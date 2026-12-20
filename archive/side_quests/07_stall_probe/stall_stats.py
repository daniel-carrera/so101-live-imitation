"""Stall and grasp statistics for an evaluation session: python stall_stats.py <eval session dir> [...]"""
import sys, glob, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.grasp import find_holds
from live_imitation.report import with_endings

def stats(S):
    S = Path(S); T = with_endings(S, [json.loads(l) for l in open(S / "eval_tries.jsonl")])
    W = 40; tot = stuck_t = 0; phase = {"before any grasp": 0, "holding the cube": 0, "after a grasp ended": 0}; n_st = 0; tries_st = set(); rows = []
    for t in T:
        z = np.load(glob.glob(f"{S}/ep_{t['episode_id']:04d}_y*.npz")[0]); q = z["states"]; a = z["actions"]; n = len(q); tot += n
        stuck = np.zeros(n, bool)
        for i in range(n - W):
            if np.abs(q[i:i + W, :5] - q[i, :5]).max() < 4.0: stuck[i:i + W] = True
        stuck[:20] = False
        holds = find_holds(q[:, 5], a[:, 5], np.abs(z["loads_pct"][:, 5])); inh = np.zeros(n, bool)
        for h in holds: inh[int(h.start_s * 20):int(h.end_s * 20)] = True
        fh = int(holds[0].start_s * 20) if holds else n + 1
        e = np.flatnonzero(np.diff(np.concatenate([[0], stuck.astype(int), [0]])))
        for s0, s1 in zip(e[::2], e[1::2]):
            p = "holding the cube" if inh[s0:s1].mean() > 0.5 else ("before any grasp" if s0 < fh else "after a grasp ended")
            phase[p] += s1 - s0; n_st += 1; tries_st.add(t["index"])
        stuck_t += int(stuck.sum())
        g = q[:, 5]; closes = int(((g[1:] < 20) & (g[:-1] >= 20)).sum())     # times the jaws came down past 20
        speed = np.abs(np.diff(q[:, :5], axis=0)).max(1) * 20
        rows.append(dict(i=t["index"], spot=t["spot"], end=t.get("ending"), ok=bool(t.get("success")), holds=len(holds), hold_s=sum(h.end_s - h.start_s for h in holds),
                         cmd=float(np.median(a[inh, 5])) if inh.any() else np.nan, mincmd=float(a[:, 5].min()), closes=closes, stuck=stuck.sum() / 20,
                         carry=float(np.median(speed[inh[1:]])) if inh[1:].sum() > 5 else np.nan, last_cmd=float(a[-20:, 5].mean()), secs=n / 20))
    print(f"\n{S.name}: {sum(r['ok'] for r in rows)}/{len(rows)} | stalls {n_st} in {len(tries_st)} tries, {stuck_t/20:.0f} s of {tot/20:.0f} s = {100*stuck_t/tot:.0f}% | by phase (s): " + ", ".join(f"{k} {v/20:.0f}" for k, v in phase.items()))
    from collections import Counter
    print("  endings:", dict(Counter(r["end"] for r in rows)))
    ng = [r for r in rows if r["end"] == "never grasped"]
    print(f"  never grasped ({len(ng)}): jaws never closed in {sum(r['closes']==0 for r in ng)}; closed at least once in {sum(r['closes']>0 for r in ng)} (typical closes {np.median([r['closes'] for r in ng]):.0f}); lowest gripper command, typical {np.median([r['mincmd'] for r in ng]):.1f}; stuck time typical {np.median([r['stuck'] for r in ng]):.1f} s")
    hold = [r for r in rows if r["holds"]]
    print(f"  tries with a grasp: {len(hold)} | command while holding, typical {np.nanmedian([r['cmd'] for r in hold]):.1f} | carry speed typical {np.nanmedian([r['carry'] for r in hold]):.1f} deg/s")
    nl = [r for r in rows if r["end"] == "never let go"]
    if nl: print(f"  never let go ({len(nl)}): held for typical {np.median([r['hold_s'] for r in nl]):.1f} s, stuck {np.median([r['stuck'] for r in nl]):.1f} s, gripper command over the last second typical {np.median([r['last_cmd'] for r in nl]):.1f}")
    return rows

if __name__ == "__main__":
    for s in sys.argv[1:]: stats(s)
