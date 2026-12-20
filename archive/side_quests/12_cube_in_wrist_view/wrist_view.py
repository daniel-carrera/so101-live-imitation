"""Where is the cube in the wrist camera's picture, frame by frame, and what does the arm do there?
The cube is found by colour (redder than the orange jaws). Builds one table per session and saves it."""
import sys, glob, json
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.grasp import find_holds
from live_imitation.buffer import training_ticks, APPROVED
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)   # tables are large and rebuilt by this script; data/ is not in git

def cube_in_view(im):
    """(area px, centre x, centre y, lowest y) of the cube in a 140x140 wrist picture; area 0 if not seen.
    Hue <= 6 on purpose: the shaded edges of the orange jaws are hue 7-8 and were being taken for a cube.
    It costs about a quarter of the cube's own pixels, so areas are relative, not true sizes."""
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] > 110) & (hsv[..., 0] <= 6) & (hsv[..., 2] > 90)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return 0, np.nan, np.nan, np.nan
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); a = int(st[k, cv2.CC_STAT_AREA])
    if a < 40: return 0, np.nan, np.nan, np.nan
    return a, float(cen[k][0]), float(cen[k][1]), float(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT])

def table(session, live):
    S = REPO / "results/sessions" / session; rows = []
    spots = {} if live else {json.loads(l)["episode_id"]: json.loads(l) for l in open(S / "eval_tries.jsonl")}
    for f in sorted(glob.glob(f"{S}/ep_*.npz")):
        z = np.load(f); ep = int(z["episode_id"]); q, a = z["states"], z["actions"]; n = len(q); g = q[:, 5]; wrist = z["images"][:, 1]   # read once: each z[...] re-reads the file
        human = z["human"].astype(bool)
        learn = training_ticks(z["human"], z["keep"], int(z["outcome_y"]), APPROVED, z["learn"] if "learn" in z.files else None).astype(bool) if live else np.zeros(n, bool)
        holds = find_holds(g, a[:, 5], np.abs(z["loads_pct"][:, 5])); inh = np.zeros(n, bool)
        for h in holds: inh[int(h.start_s * 20):int(h.end_s * 20)] = True
        first = int(holds[0].start_s * 20) if holds else n
        stuck = np.zeros(n, bool)
        for i in range(n - 40):
            if np.abs(q[i:i + 40, :5] - q[i, :5]).max() < 4.0: stuck[i:i + 40] = True
        stuck[:20] = False
        speed = np.concatenate([[0], np.abs(np.diff(q[:, :5], axis=0)).max(1) * 20])
        ahead = np.array([np.abs(q[min(i + 20, n - 1), :5] - q[i, :5]).max() for i in range(n)])      # how far the arm gets in the next second
        close = np.zeros(n, bool); close[1:] = (g[1:] < 20) & (g[:-1] >= 20)
        for i in range(n):
            ar, cx, cy, low = cube_in_view(wrist[i])
            rows.append((ep, i, ar, cx, cy, low, g[i], a[i, 5], human[i], learn[i], inh[i], i < first, i == first and bool(holds), stuck[i], speed[i], ahead[i], close[i] and i < first and not holds, *q[i, :5]))
    cols = "ep tick area cx cy low grip grip_cmd human learn holding before_grasp grasp_now stuck speed ahead empty_close pan lift elbow wflex wroll".split()
    T = np.array(rows, dtype=float); np.save(OUT / f"wrist_{session}.npy", T); json.dump(cols, open(OUT / "columns.json", "w")); return T, {c: k for k, c in enumerate(cols)}

if __name__ == "__main__":
    for s, live in (("20261219_201803", True), ("20261219_204036", False), ("20261219_160803", True), ("20261219_163515", False)):
        T, C = table(s, live); print(s, T.shape, "cube seen in", f"{100*(T[:, C['area']] > 0).mean():.0f}% of frames", flush=True)
