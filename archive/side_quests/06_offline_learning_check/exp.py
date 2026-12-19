"""One offline training run on the October clustered demonstrations. Train on rounds 1-4 (44 demonstrations),
score on round 5 (11 held-back). Variants change exactly one thing against the baseline.
  exp.py NAME [--hist none|cmd1|cmd5|q1] [--steps 6000] [--bench]"""
import sys, glob, json, time, argparse
sys.path.insert(0, '.')
import numpy as np, torch, torch.nn as nn
from live_imitation.model import LivePolicy, CURVE_DIM, CURVE_ORDER
ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--hist', default='none'); ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--bench', action='store_true'); ap.add_argument('--direct', action='store_true'); ap.add_argument('--drop', default='')
A = ap.parse_args(); O = './archive/side_quests/06_offline_learning_check/data/'; dev = torch.device('mps')
m = np.load(O + 'clustered_meta.npz'); h = np.load(O + 'clustered_hist.npz'); epi, q_all, c_all = m['episode'], m['q'], m['chunk']; N = len(epi)
P = torch.from_numpy(np.load(O + 'clustered_feats.npy')).to(dev)                     # (N, 2, 384, 10, 10) half precision
Q = torch.from_numpy(q_all).to(dev); C = torch.from_numpy(c_all).to(dev); M = torch.ones((N, 5), device=dev)
cell = m['ep_cell'][epi]; dropped = np.isin(cell, A.drop.split(',')) if A.drop else np.zeros(N, bool)
train = np.where((epi < 44) & ~dropped)[0]; test = np.load(O + 'test_idx.npy')
# Extra inputs about the recent past, each given as its difference from the current joint positions.
extra = {'none': np.zeros((N, 0), np.float32),
         'cmd1': (h['cmd'][:, :1] - q_all[:, None]).reshape(N, -1),      # the command 50 ms ago
         'cmd5': (h['cmd'] - q_all[:, None]).reshape(N, -1),             # the commands 50..250 ms ago
         'q1':   (h['pos'][:, :1] - q_all[:, None]).reshape(N, -1)}[A.hist]  # where the arm was 50 ms ago
X = torch.from_numpy((extra / np.maximum(extra[train].std(0), 1e-3)).astype(np.float32)).to(dev) if extra.shape[1] else torch.zeros((N, 0), device=dev)

from octlib import Policy
torch.manual_seed(0); pol = Policy(X.shape[1], A.direct).to(dev); pol.lock_normalization(q_all[train], c_all[train], np.ones((len(train), 5), np.float32))
opt = torch.optim.Adam(pol.parameters(), lr=3e-4); tr = torch.from_numpy(train).to(dev); losses = []; t0 = time.time(); steps = 800 if A.bench else A.steps
for s in range(steps):
    ix = tr[torch.randint(0, len(tr), (256,), device=dev)]; loss = pol.loss(P[ix], Q[ix], X[ix], C[ix], M[ix])
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0); opt.step()
    if s % 50 == 0: losses.append(loss.item())
    if A.bench and s == 199: torch.mps.synchronize(); t0 = time.time()
torch.mps.synchronize(); rate = (steps - 200 if A.bench else steps) / (time.time() - t0)
if A.bench: print(f'BENCH {A.name} {rate:.1f} steps/s', flush=True); sys.exit()
pol.eval(); torch.manual_seed(1); nz = torch.randn(11, 8, CURVE_DIM, device=dev)
def errs(idx, pic_idx=None):
    pic_idx = idx if pic_idx is None else pic_idx
    return np.abs(np.array([pol.predict(P[p:p+1], Q[n:n+1], X[n:n+1], nz).float().cpu().numpy() for n, p in zip(idx, pic_idx)]) - c_all[idx])
rng = np.random.default_rng(0); seen = rng.choice(train, 330, replace=False)
e_new, e_seen, e_scr = errs(test), errs(seen), errs(test, rng.permutation(test))
arm = lambda e: float(e[:, :, :5].mean())
r = {'name': A.name, 'hist': A.hist, 'steps': steps, 'steps_per_s': rate, 'loss': losses, 'seen': arm(e_seen), 'new': arm(e_new), 'new_scrambled_pictures': arm(e_scr),
     'new_by_slot': e_new[:, :, :5].mean(axis=(0, 2)).tolist(), 'new_grip': float(e_new[:, :, 5].mean()), 'scr_grip': float(e_scr[:, :, 5].mean())}
np.save(O + f'exp_{A.name}_err.npy', e_new); torch.save(pol.state_dict(), O + f'exp_{A.name}.pt'); json.dump(r, open(O + f'exp_{A.name}.json', 'w'))
print(f'DONE {A.name}: {steps} steps at {rate:.0f}/s, loss {np.mean(losses[-10:]):.4f} | arm error seen {r["seen"]:.2f}  held-back {r["new"]:.2f}  held-back with scrambled pictures {r["new_scrambled_pictures"]:.2f} | gripper {r["new_grip"]:.1f} (scrambled {r["scr_grip"]:.1f})', flush=True)

if A.drop:
    a_idx, b_idx = np.where((epi >= 44) & dropped)[0], np.where((epi >= 44) & ~dropped)[0]; ea, eb = errs(a_idx), errs(b_idx)
    st = lambda i: float(np.abs(np.repeat(q_all[i][:, None], 5, 1) - c_all[i])[:, :, :5].mean())
    r.update(drop=A.drop, train_demos=int(len(set(epi[train]))), new_pos=arm(ea), new_pos_grip=float(ea[:, :, 5].mean()), old_pos=arm(eb), old_pos_grip=float(eb[:, :, 5].mean()), stay_new=st(a_idx), stay_old=st(b_idx))
    json.dump(r, open(O + f'exp_{A.name}.json', 'w'))
    print(f'DROP {A.drop}: trained on {r["train_demos"]} demonstrations | held-back at positions never trained on: arm {r["new_pos"]:.2f} (stay {r["stay_new"]:.2f}), gripper {r["new_pos_grip"]:.1f} | held-back at practised positions: arm {r["old_pos"]:.2f} (stay {r["stay_old"]:.2f}), gripper {r["old_pos_grip"]:.1f}', flush=True)
