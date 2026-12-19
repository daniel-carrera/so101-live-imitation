"""Does more data close the gap? Train on 2, 5, 11, 22, 44 clustered demonstrations; score on 11 held-back ones
(the fifth run at each of the 11 cube positions), against the two no-learning guesses."""
import sys, glob, json, time
sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from live_imitation.model import FrozenDINOv2Small, LivePolicy, CURVE_DIM
O = './archive/side_quests/06_offline_learning_check/data/'; dev = torch.device('mps'); STEPS = 6000
m = np.load(O + 'clustered_meta.npz'); imgs = np.load(O + 'clustered_imgs.npy', mmap_mode='r')
epi, frame, q_all, c_all = m['episode'], m['frame'], m['q'], m['chunk']; N = len(epi)
enc = FrozenDINOv2Small(img_size=140).to(dev).eval(); t0 = time.time()
P = torch.empty((N, 2, 384, 10, 10), dtype=torch.float16, device=dev)
for i in range(N):
    with torch.inference_mode(): P[i] = enc.encode_views(torch.from_numpy(np.ascontiguousarray(imgs[i])).to(dev)).half()
Q = torch.from_numpy(q_all).to(dev); C = torch.from_numpy(c_all).to(dev); M = torch.ones((N, 5), device=dev)
print(f'encoded {N} examples in {time.time()-t0:.0f} s', flush=True)
# the two guesses: commands at the two moments 50 and 100 ms before each example, from the raw 30-a-second recording
R = '~/.cache/huggingface/lerobot/DANIELCARRERA/tolrad-clustered-v1/'
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + 'data/chunk-000/*.parquet'))]).sort_values('index')
acts = {int(e): np.stack(d['action'].values) for e, d in df.groupby('episode_index')}
def at(e, pos):
    a = acts[int(e)]; pos = max(pos, 0.0); lo = int(np.floor(pos)); fr = pos - lo; return a[lo] * (1 - fr) + a[min(lo + 1, len(a) - 1)] * fr
stay = np.repeat(q_all[:, None, :], 5, axis=1)
last = np.array([at(e, f - 1.5) for e, f in zip(epi, frame)]); before = np.array([at(e, f - 3.0) for e, f in zip(epi, frame)])
carry = last[:, None, :] + (last - before)[:, None, :] * np.arange(1, 6)[None, :, None]
rounds = {r: list(range(11 * (r - 1), 11 * r)) for r in range(1, 6)}          # demonstrations 0-10 are round 1, and so on
test_eps = rounds[5]; rng = np.random.default_rng(0)
test_idx = rng.choice(np.where(np.isin(epi, test_eps))[0], 660, replace=False)
plans = [('2 (a)', [0, 5]), ('2 (b)', [3, 9]), ('5 (a)', [0, 2, 4, 6, 8]), ('5 (b)', [1, 3, 5, 7, 10]), ('11', rounds[1]),
         ('22', rounds[1] + rounds[2]), ('44', rounds[1] + rounds[2] + rounds[3] + rounds[4])]
err = lambda pred, idx: np.abs(pred - c_all[idx])                             # (n,5,6) degrees
res = {'guesses': {'stay': err(stay[test_idx], test_idx)[:, :, :5].mean(axis=(0, 2)).tolist(), 'carry_on': err(carry[test_idx], test_idx)[:, :, :5].mean(axis=(0, 2)).tolist(),
                   'stay_grip': float(err(stay[test_idx], test_idx)[:, :, 5].mean()), 'carry_grip': float(err(carry[test_idx], test_idx)[:, :, 5].mean())}, 'runs': {}}
print('guesses on the held-back demonstrations, arm error by slot:', np.round(res['guesses']['stay'], 2), np.round(res['guesses']['carry_on'], 2), flush=True)
for name, eps in plans:
    tr = torch.from_numpy(np.where(np.isin(epi, eps))[0]).to(dev)
    torch.manual_seed(0); pol = LivePolicy(grid_size=10).to(dev)
    pol.lock_normalization(q_all[tr.cpu().numpy()], c_all[tr.cpu().numpy()], np.ones((len(tr), 5), np.float32))
    opt = torch.optim.Adam(pol.parameters(), lr=3e-4); t0 = time.time(); losses = []
    for s in range(STEPS):
        ix = tr[torch.randint(0, len(tr), (256,), device=dev)]; loss = pol.ddpm_loss(P[ix], Q[ix], C[ix], M[ix])
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0); opt.step()
        if s % 50 == 0: losses.append(loss.item())
    pol.eval(); torch.manual_seed(1); nz = torch.randn(11, 8, CURVE_DIM, device=dev)
    def predict(idx):
        out = []
        for n in idx:
            with torch.inference_mode(): out.append(pol.predict_chunks(P[n:n+1], Q[n:n+1], nz)[0].float().cpu().numpy())
        return np.array(out)
    seen_idx = rng.choice(tr.cpu().numpy(), 330, replace=False)
    e_seen, e_new = err(predict(seen_idx), seen_idx), err(predict(test_idx), test_idx)
    res['runs'][name] = {'demos': len(eps), 'examples': int(len(tr)), 'loss': losses, 'steps_per_s': STEPS / (time.time() - t0),
                         'seen': e_seen[:, :, :5].mean(axis=(0, 2)).tolist(), 'new': e_new[:, :, :5].mean(axis=(0, 2)).tolist(),
                         'seen_grip': float(e_seen[:, :, 5].mean()), 'new_grip': float(e_new[:, :, 5].mean())}
    np.save(O + f'err_new_{name.replace(" ", "")}.npy', e_new)
    print(f'{name:6s} demos: {len(tr):5d} examples, loss {np.mean(losses[-10:]):.4f} | arm error (deg) seen {np.mean(res["runs"][name]["seen"]):.2f}  held-back {np.mean(res["runs"][name]["new"]):.2f}'
          f' | gripper seen {e_seen[:, :, 5].mean():.1f} held-back {e_new[:, :, 5].mean():.1f}', flush=True)
    json.dump(res, open(O + 'more_data.json', 'w'))
np.save(O + 'test_idx.npy', test_idx)
