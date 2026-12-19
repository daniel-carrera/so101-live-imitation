import json, numpy as np, torch
from octlib import Policy, history, HIST_DIM, O, dev, CURVE_DIM
NETS = [('base', 'none', False), ('long', 'none', False), ('direct', 'none', True), ('q1', 'q1', False), ('cmd1', 'cmd1', False), ('cmd5', 'cmd5', False)]
def load(name):
    m = np.load(O + f'{name}_meta.npz'); h = np.load(O + f'{name}_hist.npz')
    return dict(epi=m['episode'], frame=m['frame'], q=m['q'], c=m['chunk'], xy=m['ep_xy'], ids=m['ep_ids'], h=h, P=torch.from_numpy(np.load(O + f'{name}_feats.npy')).to(dev))
cl, sp = load('clustered'), load('spread'); train = np.where(cl['epi'] < 44)[0]
torch.manual_seed(1); nz = torch.randn(11, 8, CURVE_DIM, device=dev); rng = np.random.default_rng(0)
test_all = np.where(cl['epi'] >= 44)[0]                                  # every example of the 11 held-back demonstrations
sp_idx = np.sort(rng.choice(len(sp['epi']), 2200, replace=False))        # spread: 55 demonstrations at new cube positions
# distance from each spread demonstration's cube to the nearest cube position trained on
tr_xy = cl['xy'][:44]; sp_dist = {int(e): float(np.min(np.linalg.norm(tr_xy - xy, axis=1))) for e, xy in zip(sp['ids'], sp['xy'])}
def stay(d, idx): return np.abs(np.repeat(d['q'][idx][:, None], 5, 1) - d['c'][idx])
def carry(d, idx):
    last, before = d['h']['cmd'][idx, 0], d['h']['cmd'][idx, 1]
    return np.abs(last[:, None] + (last - before)[:, None] * np.arange(1, 6)[None, :, None] - d['c'][idx])
out = {'spread_dist': [sp_dist[int(e)] for e in sp['epi'][sp_idx]], 'test_epi': cl['epi'][test_all].tolist(), 'test_frame': cl['frame'][test_all].tolist(),
       'test_chunk': cl['c'][test_all].tolist(), 'test_q': cl['q'][test_all].tolist(), 'nets': {},
       'guess': {'stay_test': stay(cl, test_all).tolist(), 'carry_test': carry(cl, test_all).tolist(), 'stay_spread': stay(sp, sp_idx)[:, :, :5].mean(axis=(1, 2)).tolist(), 'carry_spread': carry(sp, sp_idx)[:, :, :5].mean(axis=(1, 2)).tolist()}}
for name, kind, direct in NETS:
    pol = Policy(HIST_DIM[kind], direct).to(dev); pol.load_state_dict(torch.load(O + f'exp_{name}.pt')); pol.eval()
    scale = np.maximum(history(kind, cl['h'], cl['q'])[train].std(0), 1e-3) if HIST_DIM[kind] else None
    def run(d, idx, X=None):
        if X is None: X = history(kind, d['h'], d['q'])[idx] / scale if scale is not None else np.zeros((len(idx), 0), np.float32)
        Xt = torch.from_numpy(X.astype(np.float32)).to(dev); Q = torch.from_numpy(d['q'][idx]).to(dev)
        return np.array([pol.predict(d['P'][n:n+1], Q[k:k+1], Xt[k:k+1], nz).float().cpu().numpy() for k, n in enumerate(idx)])
    p_test = run(cl, test_all); e_test = np.abs(p_test - cl['c'][test_all]); e_sp = np.abs(run(sp, sp_idx) - sp['c'][sp_idx])
    r = {'test': e_test.tolist(), 'spread': e_sp[:, :, :5].mean(axis=(1, 2)).tolist(), 'spread_grip': e_sp[:, :, 5].mean(axis=1).tolist()}
    if kind in ('cmd1', 'cmd5'):
        # Own history: walk each held-back demonstration in order (examples are 100 ms apart). The past commands it is
        # given are its own earlier predictions, not yours. Pictures and joint positions stay as recorded.
        e_own = np.zeros_like(e_test); k_hist = 1 if kind == 'cmd1' else 5
        for ep in range(44, 55):
            rows = np.where(cl['epi'][test_all] == ep)[0]; preds = []
            for j, row in enumerate(rows):
                n = test_all[row]; past = cl['h']['cmd'][n].copy()                       # your commands 50..250 ms ago, replaced below where it has its own
                for k in range(1, 6):                                                    # k-th value = command 50*k ms ago
                    back, slot = (k + 1) // 2, (1 if k % 2 == 1 else 0)                  # 50 ms ago = previous plan's slot 1, 100 ms ago = its slot 0, ...
                    if j - back >= 0: past[k - 1] = preds[j - back][slot]
                x = ((past[:k_hist] - cl['q'][n][None]).reshape(1, -1) / scale)
                p = run(cl, np.array([n]), x)[0]; preds.append(p); e_own[row] = np.abs(p - cl['c'][n])
        r['test_own_history'] = e_own.tolist()
    out['nets'][name] = r
    print(name, 'held-back', round(float(e_test[:, :, :5].mean()), 2), '| spread (new positions)', round(float(np.mean(r['spread'])), 2), '| own history', round(float(np.array(r['test_own_history'])[:, :, :5].mean()), 2) if 'test_own_history' in r else '', flush=True)
json.dump(out, open(O + 'eval2.json', 'w'))
print('guesses: held-back stay', round(float(np.array(out['guess']['stay_test'])[:, :, :5].mean()), 2), 'carry', round(float(np.array(out['guess']['carry_test'])[:, :, :5].mean()), 2), '| spread stay', round(float(np.mean(out['guess']['stay_spread'])), 2), 'carry', round(float(np.mean(out['guess']['carry_spread'])), 2))
