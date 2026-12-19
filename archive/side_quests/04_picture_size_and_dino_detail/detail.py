import sys, glob, numpy as np, cv2, torch
sys.path.insert(0, '.')
from live_imitation.model import FrozenDINOv2Small
dev = torch.device('mps')
f = glob.glob('./results/sessions/20261217_221423/ep_0005_y*.npz')[0]
im = np.load(f)['images']
rows = [(20, 0, 'Overhead, tick 20'), (20, 1, 'Wrist, tick 20'), (105, 1, 'Wrist, tick 105'), (200, 1, 'Wrist, tick 200')]
sizes = [140, 224, 280]
feats = {}
for s in sizes:
    enc = FrozenDINOv2Small(img_size=s).to(dev).eval()
    for (t, v, _) in rows:
        x = cv2.resize(im[t, v], (s, s), interpolation=cv2.INTER_CUBIC) if s != 140 else im[t, v]
        y = enc.encode_views(torch.from_numpy(np.ascontiguousarray(x))[None].to(dev))[0].float().cpu().numpy()  # (384,g,g)
        feats[(s, t, v)] = y
allf = np.concatenate([y.reshape(384, -1).T for y in feats.values()])
mu = allf.mean(0); U, S, Vt = np.linalg.svd(allf - mu, full_matrices=False)
proj = (allf - mu) @ Vt[:3].T; lo, hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)
P = 300; pad = 12; left = 12; top = 78
W = left + 4*(P+pad); H = top + len(rows)*(P+pad+26)
sheet = np.full((H, W, 3), 255, np.uint8)
heads = [('Frame the network gets', '140 x 140 pixels'), ('Features at 140', '10 x 10 patches'), ('Features at 224', '16 x 16 patches'), ('Features at 280', '20 x 20 patches')]
for c, (a, b) in enumerate(heads):
    x = left + c*(P+pad)
    cv2.putText(sheet, a, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20,20,20), 2, cv2.LINE_AA)
    cv2.putText(sheet, b, (x, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90,90,90), 1, cv2.LINE_AA)
for r, (t, v, name) in enumerate(rows):
    y0 = top + r*(P+pad+26)
    cv2.putText(sheet, name, (left, y0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20,20,20), 1, cv2.LINE_AA)
    y0 += 26
    sheet[y0:y0+P, left:left+P] = cv2.resize(im[t, v], (P, P), interpolation=cv2.INTER_NEAREST)
    for c, s in enumerate(sizes):
        y = feats[(s, t, v)]; g = y.shape[1]
        p = ((y.reshape(384, -1).T - mu) @ Vt[:3].T - lo) / (hi - lo)
        img = (np.clip(p, 0, 1).reshape(g, g, 3) * 255).astype(np.uint8)
        x = left + (c+1)*(P+pad)
        sheet[y0:y0+P, x:x+P] = cv2.resize(img, (P, P), interpolation=cv2.INTER_NEAREST)
cv2.imwrite('detail_sizes.png', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
# numbers: cube vs jaw separability in the wrist view at tick 20
def patch(s, t, v, fx, fy):
    y = feats[(s, t, v)]; g = y.shape[1]; return y[:, min(int(fy*g), g-1), min(int(fx*g), g-1)]
def cos(a, b): return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
for s in sizes:
    cube = patch(s, 20, 1, 0.49, 0.31); jaw = patch(s, 20, 1, 0.33, 0.9); table = patch(s, 20, 1, 0.2, 0.3)
    print(s, 'cube~jaw', round(cos(cube, jaw), 2), 'cube~table', round(cos(cube, table), 2))
    y = feats[(s, 20, 0)]; g = y.shape[1]; cubeo = patch(s, 20, 0, 0.585, 0.645)
    sim = np.einsum('cij,c->ij', y, cubeo) / np.linalg.norm(y, axis=0) / np.linalg.norm(cubeo)
    print('   overhead: patches matching cube patch >0.6:', int((sim > 0.6).sum()), 'of', g*g, ' second best', round(float(np.sort(sim.ravel())[-2]), 2))
