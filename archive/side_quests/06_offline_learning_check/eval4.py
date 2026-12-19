import json, numpy as np, torch
from octlib import Policy, O, dev, CURVE_DIM
# 1) cube-position readout trained on the 55 spread positions (varied), tested on the clustered ones
pol = Policy(0, False).to(dev); pol.load_state_dict(torch.load(O + 'exp_base.pt')); pol.eval()
def early(name):
    m = np.load(O + f'{name}_meta.npz'); idx = np.where(m['frame'] < 90)[0]; P = torch.from_numpy(np.load(O + f'{name}_feats.npy', mmap_mode='r')[idx]).to(dev)
    with torch.inference_mode(): z = torch.cat([pol.spatial_head(P[i:i+256].float()) for i in range(0, len(idx), 256)]).cpu().numpy()
    return m['episode'][idx], z, P[:, 0].float().mean(dim=(2, 3)).cpu().numpy(), P[:, 0].float().reshape(len(idx), -1).cpu().numpy(), m['ep_xy'][np.searchsorted(m['ep_ids'], m['episode'][idx])]
ce, cz, craw, cgrid, cxy = early('clustered'); se, sz, sraw, sgrid, sxy = early('spread')
def ridge(Xtr, Ytr, lam):
    mu, my = Xtr.mean(0), Ytr.mean(0); X = (Xtr - mu).astype(np.float64); K = X @ X.T; a = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), Ytr - my)
    return lambda Xn: (Xn - mu).astype(np.float64) @ X.T @ a + my
res = {}
half = se % 2 == 0                                    # pick the strength on half the spread demonstrations, never on the test set
for label, (s, c) in {'head': (sz, cz), 'pooled': (sraw, craw), 'patches': (sgrid, cgrid)}.items():
    lam = min((1e-5, 1e-4, 1e-3, 1e-2, 1e-1), key=lambda l: np.linalg.norm(ridge(s[half], sxy[half], l)(s[~half]) - sxy[~half], axis=1).mean())
    within = np.linalg.norm(ridge(s[half], sxy[half], lam)(s[~half]) - sxy[~half], axis=1).mean(); e = np.linalg.norm(ridge(s, sxy, lam)(c) - cxy, axis=1).mean()
    res[label] = [float(within), float(e)]; print(f'readout from {label:8s}: trained on spread -> other spread demonstrations {within:5.1f} mm, clustered demonstrations {e:5.1f} mm (strength {lam})')
json.dump(res, open(O + 'eval4.json', 'w'))
