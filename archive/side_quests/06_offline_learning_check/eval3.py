import json, numpy as np, torch
from octlib import Policy, O, dev
r = json.load(open(O + 'eval2.json')); c = np.array(r['test_chunk']); names = ['base', 'long', 'direct', 'q1', 'cmd1', 'cmd5']
arm = lambda e: np.asarray(e)[:, :, :5].mean(axis=(1, 2))
# --- decision moments, from your commands alone ---
grip = np.abs(c[:, 4, 5] - c[:, 0, 5]) > 2.0                                   # gripper opening or closing within 200 ms
bend = np.abs((c[:, 4, :5] - c[:, 2, :5]) - (c[:, 2, :5] - c[:, 0, :5])).mean(1)
turn = (bend > np.quantile(bend, 0.85)) & ~grip                                # arm speeding up, slowing or changing direction
steady = ~grip & ~turn; cats = {'gripper opening or closing': grip, 'arm changing speed or direction': turn, 'steady motion or still': steady}
print('share of held-back moments:', {k: f'{v.mean()*100:.0f}%' for k, v in cats.items()})
tab = {'stay': arm(r['guess']['stay_test']), 'carry_on': arm(r['guess']['carry_test']), **{n: arm(r['nets'][n]['test']) for n in names}}
gtab = {'stay': np.asarray(r['guess']['stay_test'])[:, :, 5].mean(1), 'carry_on': np.asarray(r['guess']['carry_test'])[:, :, 5].mean(1), **{n: np.asarray(r['nets'][n]['test'])[:, :, 5].mean(1) for n in names}}
res = {'moments': {k: {n: float(v[m].mean()) for n, v in tab.items()} for k, m in cats.items()}, 'moments_grip': {n: float(v[grip].mean()) for n, v in gtab.items()}}
for k in cats: print(f'  {k:34s}', {n: round(x, 2) for n, x in res['moments'][k].items()})
print('  gripper joint error while gripper is opening or closing', {n: round(x, 1) for n, x in res['moments_grip'].items()})
# --- new cube positions: error against distance to the nearest position trained on ---
d = np.array(r['spread_dist']); bins = [(0, 15), (15, 30), (30, 45), (45, 200)]
print('spread demonstrations by distance (mm):', {f'{a}-{b}': int(((d >= a) & (d < b)).sum()) for a, b in bins}, 'max', round(float(d.max())))
res['distance'] = {f'{a}-{b}': {n: float(np.asarray(r['nets'][n]['spread'])[(d >= a) & (d < b)].mean()) for n in names} | {'stay': float(np.asarray(r['guess']['stay_spread'])[(d >= a) & (d < b)].mean())} for a, b in bins}
for k, v in res['distance'].items(): print(f'  {k:8s}', {n: round(x, 2) for n, x in v.items()})
# --- the head: pinned values, and can the cube position be read from its 512-number summary? ---
pol = Policy(0, False).to(dev); pol.load_state_dict(torch.load(O + 'exp_base.pt')); pol.eval()
def early(name):
    m = np.load(O + f'{name}_meta.npz'); idx = np.where(m['frame'] < 90)[0]                    # first 3 s: cube not yet touched
    P = torch.from_numpy(np.load(O + f'{name}_feats.npy', mmap_mode='r')[idx]).to(dev)
    with torch.inference_mode(): z = torch.cat([pol.spatial_head(P[i:i+256].float()) for i in range(0, len(idx), 256)]).cpu().numpy()
    raw = P[:, 0].float().mean(dim=(2, 3)).cpu().numpy()                                       # overhead camera, features averaged over the picture
    grid = P[:, 0].float().reshape(len(idx), -1).cpu().numpy()                                 # overhead camera, all 100 patches kept in place
    xy = m['ep_xy'][np.searchsorted(m['ep_ids'], m['episode'][idx])]; return m['episode'][idx], z, raw, grid, xy
ce, cz, craw, cgrid, cxy = early('clustered'); se, sz, sraw, sgrid, sxy = early('spread'); tr, te = ce < 44, ce >= 44
print('head summary: share of values at the limit (|value| > 0.99):', round(float((np.abs(cz) > 0.99).mean()) * 100, 1), '% | beyond 0.9:', round(float((np.abs(cz) > 0.9).mean()) * 100, 1), '% | values that never change sign:', int(((cz > 0).all(0) | (cz < 0).all(0)).sum()), 'of 512')
print('   typical size of a value', round(float(np.abs(cz).mean()), 2), '| spread of each value across pictures (std)', round(float(cz.std(0).mean()), 2))
res['pinned'] = float((np.abs(cz) > 0.99).mean())
def ridge(Xtr, Ytr, lam):
    mu, my = Xtr.mean(0), Ytr.mean(0); X = Xtr - mu; K = X @ X.T; a = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Ytr - my)
    return lambda Xn: (Xn - mu) @ X.T @ a + my
res['readout'] = {}
for label, (a, b, s) in {'head summary (512 numbers)': (cz, cz, sz), 'DINOv2 features averaged over the picture': (craw, craw, sraw), 'DINOv2 features, all patches in place': (cgrid, cgrid, sgrid)}.items():
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        f = ridge(a[tr], cxy[tr], lam); e_seen = np.linalg.norm(f(b[te]) - cxy[te], axis=1).mean(); e_new = np.linalg.norm(f(s) - sxy, axis=1).mean()
        if best is None or e_new < best[1]: best = (e_seen, e_new, lam)
    res['readout'][label] = best[:2]; print(f'   cube position read from {label:44s}: off by {best[0]:5.1f} mm at practised positions, {best[1]:5.1f} mm at new positions')
print('   for scale: guessing the average position for every picture is off by', round(float(np.linalg.norm(sxy - cxy[tr].mean(0), axis=1).mean()), 1), 'mm at new positions')
json.dump(res, open(O + 'eval3.json', 'w'))
