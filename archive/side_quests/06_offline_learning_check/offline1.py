import sys, glob, time, json
sys.path.insert(0, '.')
import numpy as np, torch
from live_imitation.buffer import extract_human_chunks
from live_imitation.model import FrozenDINOv2Small, LivePolicy, CURVE_DIM
S = './results/sessions/20261217_221423/'
OUT = './archive/side_quests/06_offline_learning_check/offline1.json'
STEPS = 6000; dev = torch.device('mps')
eps = {}
for f in sorted(glob.glob(S + 'ep_*.npz')):
    z = np.load(f); eps[int(z['episode_id'])] = {k: z[k] for k in z.files}
E = {i: extract_human_chunks(e['states'], e['actions'], e['human']) for i, e in eps.items()}
E = {i: v for i, v in E.items() if len(v[0])}
enc = FrozenDINOv2Small(img_size=140).to(dev).eval()
def feats(imgs):
    out = []
    for im in imgs:
        with torch.inference_mode(): out.append(enc.encode_views(torch.from_numpy(im).to(dev)).half())
    return torch.stack(out)
D = {i: (feats(eps[i]['images'][E[i][0]]),) + tuple(torch.from_numpy(a).to(dev) for a in E[i][1:]) for i in E}
cat = lambda ids, j: torch.cat([D[i][j] for i in ids])
q2, c2, m2 = (cat([1, 2], j).float().cpu().numpy() for j in (1, 2, 3))

def simple_guesses(ep, idx):
    """Two guesses that use no learning. stay: the arm's current position, for all five slots.
    carry_on: the last command plus the last change in command, repeated."""
    q, a = eps[ep]['states'], eps[ep]['actions']
    stay = np.repeat(q[idx][:, None, :], 5, axis=1)
    last, before = a[np.maximum(idx - 1, 0)], a[np.maximum(idx - 2, 0)]
    carry = last[:, None, :] + (last - before)[:, None, :] * np.arange(1, 6)[None, :, None]
    return stay, carry

def score(pred, target):            # (n,5,6) each -> error in degrees per slot for arm joints, and for the gripper
    e = np.abs(pred - target)
    return e[:, :, :5].mean(axis=(0, 2)).tolist(), e[:, :, 5].mean(axis=0).tolist()

res = {}
for hold in (1, 2, 8):
    tr = [i for i in D if i != hold]; P, Q, C, M = (cat(tr, j) for j in range(4))
    torch.manual_seed(0); pol = LivePolicy(grid_size=10).to(dev); pol.lock_normalization(q2, c2, m2)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4); losses = []
    for s in range(STEPS):
        ix = torch.randint(0, len(P), (256,), device=dev); loss = pol.ddpm_loss(P[ix], Q[ix], C[ix], M[ix])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0); opt.step()
        if s % 50 == 0: losses.append(float(loss))
    pol.eval(); torch.manual_seed(1); nz = torch.randn(11, 8, CURVE_DIM, device=dev)
    def predict(Pt, Qt, rows):
        out = []
        for n in rows:
            with torch.inference_mode(): out.append(pol.predict_chunks(Pt[n:n+1], Qt[n:n+1], nz)[0].float().cpu().numpy())
        return np.array(out)
    r = {'train_chunks': int(len(P)), 'loss': losses}
    # unseen: the held-out episode, only chunks where all five slots are real
    Pt, Qt, Ct, Mt = D[hold]; full = (Mt.sum(1) == 5).nonzero()[:, 0].cpu().numpy()
    tgt = Ct[full].float().cpu().numpy(); idx = E[hold][0][full]
    stay, carry = simple_guesses(hold, idx)
    r['unseen'] = {'n': int(len(full)), 'network': score(predict(Pt, Qt, full), tgt), 'stay': score(stay, tgt), 'carry_on': score(carry, tgt)}
    # seen: 300 random full chunks from the episodes it trained on
    rng = np.random.default_rng(0); pn, tg, st, ca = [], [], [], []
    for i in tr:
        Pi, Qi, Ci, Mi = D[i]; fi = (Mi.sum(1) == 5).nonzero()[:, 0].cpu().numpy()
        if not len(fi): continue
        fi = rng.choice(fi, size=min(len(fi), 25), replace=False)
        pn.append(predict(Pi, Qi, fi)); tg.append(Ci[fi].float().cpu().numpy()); a, b = simple_guesses(i, E[i][0][fi]); st.append(a); ca.append(b)
    pn, tg, st, ca = map(np.concatenate, (pn, tg, st, ca))
    r['seen'] = {'n': int(len(tg)), 'network': score(pn, tg), 'stay': score(st, tg), 'carry_on': score(ca, tg)}
    res[hold] = r
    f = lambda x: ' '.join(f'{v:5.2f}' for v in x[0])
    print(f'held-out episode {hold}: trained on {len(P)} chunks, final loss {np.mean(losses[-10:]):.4f}')
    for part in ('seen', 'unseen'):
        print(f'  {part:6s} n={r[part]["n"]:3d}  arm error by slot (deg)  network {f(r[part]["network"])} | stay {f(r[part]["stay"])} | carry on {f(r[part]["carry_on"])}', flush=True)
    json.dump(res, open(OUT, 'w'))
