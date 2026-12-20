"""Offline: retrain on the 20 saved episodes of the first reviewed session, once with the head trained as now and
once with the head FROZEN at its random starting weights (only the planner learns). Compare the error against the
driving on held-out episodes, and how well one layer can read the cube's spot from the head's output."""
import sys, glob, json, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.buffer import extract_human_chunks, training_ticks, APPROVED
from live_imitation.model import FrozenDINOv2Small, LivePolicy, CURVE_DIM

L = REPO / "results/sessions/20261219_160803"; S = REPO / "results/sessions/20261219_163515"
HELD = (5, 10, 15, 20); STEPS = 20000; CHECK = (2500, 5000, 10000, 20000); dev = torch.device("mps")
enc = FrozenDINOv2Small(img_size=140).to(dev).eval()
def feats(imgs):                      # (n, 2, 140, 140, 3) -> (n, 2, 384, 10, 10) half precision, on the chip
    out = []
    for a in range(0, len(imgs), 64):
        with torch.inference_mode():
            v = torch.from_numpy(imgs[a:a + 64].reshape(-1, 140, 140, 3)).to(dev)
            out.append(enc.encode_views(v).half().reshape(-1, 2, 384, 10, 10))
    return torch.cat(out)

# ---- training data: the ticks the live session learned from, cut into 5-slot chunks exactly as the buffer does
D = {}
for f in sorted(glob.glob(f"{L}/ep_*.npz")):
    z = np.load(f); ep = int(z["episode_id"])
    learn = training_ticks(z["human"], z["keep"], int(z["outcome_y"]), APPROVED, z["learn"] if "learn" in z.files else None)
    idx, q, c, m = extract_human_chunks(z["states"], z["actions"], learn)
    if len(idx): D[ep] = (feats(z["images"][idx]), torch.from_numpy(q).to(dev), torch.from_numpy(c).to(dev), torch.from_numpy(m).to(dev), z["states"][idx])
cat = lambda ids, j: torch.cat([D[i][j] for i in ids])
train = [i for i in D if i not in HELD]; P, Q, C, M = (cat(train, j) for j in range(4))
q2, c2, m2 = (cat([1, 2], j).float().cpu().numpy() for j in (1, 2, 3))
print(f"training chunks {len(P)} from {len(train)} episodes; held out: episodes {HELD} with {sum(len(D[i][0]) for i in HELD)} chunks", flush=True)

# ---- probe data: frames of the 45 evaluation tries before the jaws first close
T = {json.loads(l)["episode_id"]: json.loads(l) for l in open(S / "eval_tries.jsonl")}
pp, spot, tri = [], [], []
for ep, t in sorted(T.items()):
    z = np.load(glob.glob(f"{S}/ep_{ep:04d}_y*.npz")[0]); g = z["states"][:, 5]
    op = int(np.argmax(g > 30)); cl = np.flatnonzero(g[op:] < 20); end = op + int(cl[0]) if len(cl) else len(g)
    idx = np.arange(4, end, 4); pp.append(feats(z["images"][idx])); spot += [t["spot"]] * len(idx); tri += [ep] * len(idx)
PP = torch.cat(pp); spot = np.array(spot); tri = np.array(tri); CL = sorted(set(spot)); Y = torch.tensor([CL.index(s) for s in spot])
fold = np.zeros(len(spot), int)
for s in CL:
    for k, e in enumerate(sorted(set(tri[spot == s]))): fold[tri == e] = k
def probe(X):
    pred = torch.empty(len(spot), dtype=torch.long)
    for k in range(5):
        tr, te = torch.tensor(fold != k), torch.tensor(fold == k); A, B = X[tr], X[te]; mu, sd = A.mean(0), A.std(0) + 1e-6; A, B = (A - mu) / sd, (B - mu) / sd
        torch.manual_seed(0); lin = torch.nn.Linear(A.shape[1], len(CL)); torch.nn.init.zeros_(lin.weight); torch.nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lin(A), Y[tr]) + 5.0 / len(A) * (lin.weight ** 2).sum(); loss.backward(); return loss
        opt.step(closure)
        with torch.no_grad(): pred[te] = lin(B).argmax(1)
    return float((pred == Y).float().mean())

def evaluate(pol):
    pol.eval(); torch.manual_seed(1); nz = torch.randn(11, 8, CURVE_DIM, device=dev); arm, grip, stay, n = [], [], [], 0
    for i in HELD:
        Pi, Qi, Ci, Mi, qi = D[i]; full = (Mi.sum(1) == 5).nonzero()[:, 0].cpu().numpy()
        for k in full[::2]:
            with torch.inference_mode(): pr = pol.predict_chunks(Pi[k:k + 1], Qi[k:k + 1], nz).float().mean(0).cpu().numpy()
            tg = Ci[k].float().cpu().numpy(); arm.append(np.abs(pr - tg)[:, :5].mean()); grip.append(np.abs(pr - tg)[:, 5].mean()); stay.append(np.abs(qi[k][None] - tg)[:, :5].mean())
    with torch.inference_mode(): Z = torch.cat([pol.spatial_head(PP[a:a + 256].float()).cpu() for a in range(0, len(PP), 256)])
    pol.train(); return dict(arm=float(np.mean(arm)), grip=float(np.mean(grip)), stay=float(np.mean(stay)), n=len(arm), probe=probe(Z))

res = {}
for arm in ("trained head (as now)", "frozen random head"):
    for seed in (0, 1):
        torch.manual_seed(seed); pol = LivePolicy(grid_size=10).to(dev); pol.lock_normalization(q2, c2, m2)
        if arm.startswith("frozen"):
            for p in pol.spatial_head.parameters(): p.requires_grad_(False)
        opt = torch.optim.Adam([p for p in pol.parameters() if p.requires_grad], lr=3e-4); t0 = time.time(); ls = []
        for s in range(1, STEPS + 1):
            ix = torch.randint(0, len(P), (256,), device=dev); loss = pol.ddpm_loss(P[ix], Q[ix], C[ix], M[ix])
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0); opt.step(); ls.append(float(loss)) if s % 20 == 0 else None
            if s in CHECK:
                r = evaluate(pol); r["loss"] = float(np.mean(ls[-50:])); res[f"{arm}|{seed}|{s}"] = r
                print(f"{arm:22s} seed {seed} step {s:6d}: training loss {r['loss']:.4f} | held-out error vs the driving: arm {r['arm']:.2f} deg, gripper {r['grip']:.2f} (doing nothing: {r['stay']:.2f}; n={r['n']}) | spot read from the head {100*r['probe']:.0f}% | {time.time()-t0:.0f} s", flush=True)
                json.dump(res, open(Path(__file__).parent / "frozen_head.json", "w"), indent=1)
