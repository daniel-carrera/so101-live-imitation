"""What does the trained head keep of where the cube is? Offline, on the first frames of the 45 evaluation tries
(arm at Home, cube at a known spot) of the first reviewed network."""
import sys, glob, json
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.model import FrozenDINOv2Small, LivePolicy, CURVE_DIM
from live_imitation.buffer import training_ticks, APPROVED

S = REPO / "results/sessions/20261219_163515"; L = REPO / "results/sessions/20261219_160803"
dev = torch.device("mps")
enc = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(dev).eval()
pol = LivePolicy(grid_size=10).to(dev).eval(); pol.load_state_dict(torch.load(L / "policy.pt", map_location=dev)["model_state_dict"])
torch.manual_seed(0); fresh = LivePolicy(grid_size=10).to(dev).eval()          # same head, never trained
gen = torch.Generator().manual_seed(0); NOISE = [torch.randn(11, 8, CURVE_DIM, generator=gen).to(dev) for _ in range(3)]

@torch.inference_mode()
def patches(front, wrist):
    return enc.encode_views(torch.from_numpy(np.stack([front, wrist])).to(dev)).unsqueeze(0).float()
@torch.inference_mode()
def plan(p, q):       # mean plan, (5, 6) degrees
    qt = torch.from_numpy(np.asarray(q, np.float32)).to(dev).unsqueeze(0)
    return np.mean([pol.predict_chunks(p, qt, noise=n).cpu().numpy().mean(0) for n in NOISE], axis=0)

T = {json.loads(l)["episode_id"]: json.loads(l) for l in open(S / "eval_tries.jsonl")}
rows = []
for ep, t in sorted(T.items()):
    z = np.load(glob.glob(f"{S}/ep_{ep:04d}_y*.npz")[0]); k = 4
    rows.append(dict(ep=ep, spot=t["spot"], role=t["role"], front=z["images"][k, 0], wrist=z["images"][k, 1], q=z["states"][k]))
spots = np.array([r["spot"] for r in rows]); roles = np.array([r["role"] for r in rows])
print("arm pose at the frame used (tick 4): spread across the 45 tries, deg per joint:", np.round(np.std([r["q"] for r in rows], axis=0), 2))
P = [patches(r["front"], r["wrist"]) for r in rows]
with torch.inference_mode():
    F = {"DINOv2 patches, overhead (frozen)": np.stack([p[0, 0].cpu().numpy().ravel() for p in P]),
         "head output, trained (512 numbers)": np.stack([pol.spatial_head(p)[0].cpu().numpy() for p in P]),
         "head output, never trained": np.stack([fresh.spatial_head(p)[0].cpu().numpy() for p in P]),
         "head, after its two conv layers (trained)": np.stack([pol.spatial_head.conv(p.reshape(1, 768, 10, 10))[0].cpu().numpy().ravel() for p in P])}

def readout(X):
    """Leave one try out; name its spot from the nearest other try. Also: how far apart are different spots, against the same spot?"""
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); D = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(D, np.inf)
    hit = spots[D.argmin(1)] == spots
    same = spots[:, None] == spots[None]; off = ~np.eye(len(X), dtype=bool)
    return hit, float(np.median(D[~same]) / np.median(D[same & off]))
print("\nCan the cube's spot be read back? (45 tries, 9 spots, 5 each; guessing = 11%)")
for name, X in F.items():
    hit, ratio = readout(X)
    print(f"  {name:44s}: spot named correctly {hit.mean()*100:3.0f}%  (practice {hit[roles=='practice'].mean()*100:3.0f}%, test {hit[roles=='test'].mean()*100:3.0f}%) | different spots are {ratio:.2f}x as far apart as the same spot")

# How much of the head's output moves with the spot at all?
Z = F["head output, trained (512 numbers)"]
between = np.var([Z[spots == s].mean(0) for s in sorted(set(spots))], axis=0); total = Z.var(0)
print(f"\nhead output: {np.mean(between/ (total+1e-12) > 0.5)*100:.0f}% of its 512 numbers vary mostly with the spot; saturated (|value| > 0.98) in {np.mean(np.abs(Z) > 0.98)*100:.0f}% of entries")

# Does the PLAN at Home depend on the spot? Swap only the overhead picture; wrist picture and joints kept.
rng = np.random.default_rng(0); same_d, diff_d, size = [], [], []
base = [plan(P[i], rows[i]["q"]) for i in range(len(rows))]
for i, r in enumerate(rows):
    mot = base[i][4, :5] - r["q"][:5]; size.append(np.abs(mot).max())
    for kind, pool in (("same", np.flatnonzero((spots == r["spot"]) & (np.arange(len(rows)) != i))), ("diff", np.flatnonzero(spots != r["spot"]))):
        for j in rng.choice(pool, 2, replace=False):
            p2 = patches(rows[j]["front"], r["wrist"]); d = np.abs(plan(p2, r["q"])[4, :5] - base[i][4, :5]).max()
            (same_d if kind == "same" else diff_d).append(d)
print(f"\nPLAN from Home (where the arm should be 0.25 s later, largest joint): it asks for {np.median(size):.2f} deg of motion")
print(f"  overhead picture replaced by another try, SAME spot:      plan changes by {np.median(same_d):.2f} deg (75th pct {np.percentile(same_d,75):.2f})")
print(f"  overhead picture replaced by another try, DIFFERENT spot: plan changes by {np.median(diff_d):.2f} deg (75th pct {np.percentile(diff_d,75):.2f})")
B = np.array([b[4, :5] - r["q"][:5] for b, r in zip(base, rows)]); J = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll"]
print("  the plan's first move by spot (pan, lift, elbow):", {s: [round(float(v), 1) for v in B[spots == s].mean(0)[:3]] for s in sorted(set(spots))})

# What was there to learn from about leaving Home? Learned ticks in the first 3 s of each live episode, by spot.
by = {}
for f in sorted(glob.glob(f"{L}/ep_*.npz")):
    z = np.load(f); ep = int(z["episode_id"]); l = training_ticks(z["human"], z["keep"], int(z["outcome_y"]), APPROVED, z["learn"] if "learn" in z.files else None).astype(bool)
    q = z["states"]; home = np.abs(q[:, :5] - q[0, :5]).max(1) < 15          # still within 15 deg of where it started
    by.setdefault("all", [0, 0, 0]); by["all"][0] += 1; by["all"][1] += int((l & home).sum()); by["all"][2] += int(l.sum())
n, a, b = by["all"]; print(f"\nTRAINING DATA: {n} episodes; {a/20:.1f} s learned from while the arm was still within 15 deg of Home, of {b/20:.0f} s learned from in all")
