"""A one-layer probe: from one frame's features, name which of the nine spots the cube is on. Frames from the
whole approach (start of the try until the jaws first close), not only Home. Fitted on some tries, asked about
tries it never saw. Offline."""
import sys, glob, json, warnings
from pathlib import Path
import numpy as np, torch
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.model import FrozenDINOv2Small, LivePolicy

S = REPO / ("results/sessions/" + (sys.argv[1] if len(sys.argv) > 2 else "20261219_163515")); L = REPO / ("results/sessions/" + (sys.argv[2] if len(sys.argv) > 2 else "20261219_160803"))
dev = torch.device("mps")
enc = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(dev).eval()
pol = LivePolicy(grid_size=10).to(dev).eval(); pol.load_state_dict(torch.load(L / "policy.pt", map_location=dev)["model_state_dict"])
torch.manual_seed(0); fresh = LivePolicy(grid_size=10).to(dev).eval()

T = {json.loads(l)["episode_id"]: json.loads(l) for l in open(S / "eval_tries.jsonl")}
feat = {k: [] for k in ("joints", "dino_front", "dino_wrist", "head", "head_fresh")}; spot, tri, tsec, far = [], [], [], []
for ep, t in sorted(T.items()):
    z = np.load(glob.glob(f"{S}/ep_{ep:04d}_y*.npz")[0]); q = z["states"]; g = q[:, 5]
    op = int(np.argmax(g > 30)); cl = np.flatnonzero(g[op:] < 20); end = op + int(cl[0]) if len(cl) else len(q)   # cube untouched before this
    idx = np.arange(4, end, 4)
    for a in range(0, len(idx), 64):
        b = idx[a:a + 64]
        with torch.inference_mode():
            v = torch.from_numpy(z["images"][b].reshape(-1, 140, 140, 3)).to(dev)
            p = enc.encode_views(v).float().reshape(len(b), 2, 384, 10, 10)
            feat["dino_front"].append(p[:, 0].reshape(len(b), -1).cpu().numpy()); feat["dino_wrist"].append(p[:, 1].reshape(len(b), -1).cpu().numpy())
            feat["head"].append(pol.spatial_head(p).cpu().numpy()); feat["head_fresh"].append(fresh.spatial_head(p).cpu().numpy())
        feat["joints"].append(q[b])
    spot += [t["spot"]] * len(idx); tri += [ep] * len(idx); tsec += list(idx / 20); far += list(np.abs(q[idx, :5] - q[4, :5]).max(1))
feat = {k: np.concatenate(v) for k, v in feat.items()}; spot = np.array(spot); tri = np.array(tri); tsec = np.array(tsec); far = np.array(far)
feat["head + joints"] = np.hstack([feat["head"], feat["joints"]])
print(f"{len(spot)} frames from {len(T)} tries, cube untouched; per spot:", {s: int((spot == s).sum()) for s in sorted(set(spot))})

# Five rounds: in each, one try per spot is held out (9 tries), the probe is fitted on the other 36.
order = {s: sorted(set(tri[spot == s])) for s in sorted(set(spot))}
fold = np.zeros(len(spot), int)
for s, eps in order.items():
    for k, e in enumerate(eps): fold[tri == e] = k
CLASSES = sorted(set(spot)); Y = torch.tensor([CLASSES.index(s) for s in spot])
def fit_one_layer(Xtr, ytr, Xte, big):
    """Scale each input, (for the 38,400-number patch grids: keep the 256 strongest directions), then ONE linear layer + softmax."""
    Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if big:
        torch.manual_seed(0); _, _, V = torch.pca_lowrank(Xtr, q=256, center=False, niter=4); Xtr, Xte = Xtr @ V, Xte @ V
        sd2 = Xtr.std(0) + 1e-6; Xtr, Xte = Xtr / sd2, Xte / sd2
    torch.manual_seed(0); lin = torch.nn.Linear(Xtr.shape[1], len(CLASSES)); torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lin(Xtr), ytr) + 5.0 / len(Xtr) * (lin.weight ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad(): return lin(Xte).argmax(1)
def probe(X, big=False):
    pred = torch.empty(len(spot), dtype=torch.long)
    for k in range(5):
        tr, te = fold != k, fold == k
        pred[torch.tensor(te)] = fit_one_layer(X[tr], Y[torch.tensor(tr)], X[te], big)
    return (pred == Y).numpy()
stage = {"at Home (within 5 deg)": far < 5, "reaching (5 to 40 deg from Home)": (far >= 5) & (far < 40), "far out (over 40 deg)": far >= 40, "all frames": np.ones(len(spot), bool)}
print("frames per stage:", {k: int(v.sum()) for k, v in stage.items()})
names = [("joints", "the six joint angles only", False), ("dino_front", "DINOv2 patches, overhead (frozen)", True), ("dino_wrist", "DINOv2 patches, wrist (frozen)", True),
         ("head_fresh", "head, never trained", False), ("head", "head, trained (512 numbers)", False), ("head + joints", "trained head + joint angles", False)]
print("\nSpot named correctly by the probe on tries it never saw (guessing = 11%)")
print(f"  {'features':36s}" + "".join(f"{k.split(' (')[0]:>12s}" for k in stage))
out = {}
for key, label, big in names:
    hit = probe(feat[key], big); out[key] = hit
    print(f"  {label:36s}" + "".join(f"{100*hit[m].mean():11.0f}%" for m in stage.values()))
np.savez(Path(__file__).parent / f"spot_probe_hits_{S.name}.npz", spot=spot, tri=tri, tsec=tsec, far=far, **{k.replace(" + ", "_"): v for k, v in out.items()})
h = out["head"]; print("\ntrained head, by spot:", {s: f"{100*h[spot==s].mean():.0f}%" for s in sorted(set(spot))})
