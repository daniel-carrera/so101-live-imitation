"""Does the network's plan depend on where the cube is in the pictures? Offline: the saved network, recorded frames."""
import sys, glob, json, pickle
import numpy as np, torch
REPO = '.'
sys.path.insert(0, REPO)
from live_imitation.model import FrozenDINOv2Small, LivePolicy, CURVE_DIM

S = REPO + '/results/sessions/20261219_163515'
NET = REPO + '/results/sessions/20261219_160803/policy.pt'
dev = torch.device('mps')
enc = FrozenDINOv2Small(img_size=140, pretrained=True, use_hub=False).to(dev).eval()
pol = LivePolicy(grid_size=enc.grid_size).to(dev).eval()
pol.load_state_dict(torch.load(NET, map_location=dev)['model_state_dict'], strict=True)
gen = torch.Generator().manual_seed(0)
NOISE = [torch.randn(11, 8, CURVE_DIM, generator=gen).to(dev) for _ in range(3)]

@torch.inference_mode()
def plan(front, wrist, joints):
    """Mean over 3 fixed noise draws x 8 candidates: (5 slots, 6 joints) in degrees."""
    views = torch.from_numpy(np.stack([front, wrist])).to(dev)
    patches = enc.encode_views(views).unsqueeze(0)
    q = torch.from_numpy(np.asarray(joints, np.float32)).to(dev).unsqueeze(0)
    return np.mean([pol.predict_chunks(patches, q, noise=n).cpu().numpy().mean(axis=0) for n in NOISE], axis=0)

tries = {json.loads(l)['episode_id']: json.loads(l) for l in open(S + '/eval_tries.jsonl')}
stalls = pickle.load(open('/private/tmp/claude-501/s/389715556332/scratchpad/stalls.pkl', 'rb'))
E = {}
for ep in sorted(tries):
    z = np.load(glob.glob(f'{S}/ep_{ep:04d}_y*.npz')[0])
    q = z['states']; g = q[:, 5]
    opened = int(np.argmax(g > 30)); closes = np.flatnonzero(g[opened:] < 20)
    first_close = opened + int(closes[0]) if len(closes) else len(g)       # before this the cube has not been touched by the jaws
    E[ep] = dict(images=z['images'], q=q, pt=z['plan_ticks'], pc=z['plan_chunks'], spot=tries[ep]['spot'], clean_until=first_close)

# 1. Do offline plans match the plans recorded on the rig?
errs, spread = [], []
for ep in list(E)[:6]:
    e = E[ep]
    for i in range(5, len(e['pt']), 12):
        t = e['pt'][i]
        mine = plan(e['images'][t, 0], e['images'][t, 1], e['q'][t])
        errs.append(np.abs(mine[:, :5] - e['pc'][i].mean(axis=0)[:, :5]).max()); spread.append(e['pc'][i][:, :, :5].std(axis=0).max())
print(f'CHECK offline vs recorded plans ({len(errs)} plans): largest joint difference median {np.median(errs):.2f} deg, 90th pct {np.percentile(errs,90):.2f}; spread between the rig\'s own 8 candidates {np.median(spread):.2f}')

def motion(p):   # what the plan does over its 0.25 s, arm joints
    return p[4, :5] - p[0, :5]

def donors(ep, t, same_spot):
    """Ticks from other tries, cube untouched, arm pose closest to this one."""
    q0, out = E[ep]['q'][t, :5], []
    for other, e in E.items():
        if other == ep or (e['spot'] == E[ep]['spot']) != same_spot:
            continue
        idx = np.arange(20, e['clean_until'])
        if not len(idx):
            continue
        d = np.abs(e['q'][idx, :5] - q0).max(axis=1); k = int(np.argmin(d))
        out.append((float(d[k]), other, int(idx[k])))
    return sorted(out)[:2]

def probe(moments, label):
    rows = []
    for ep, t in moments:
        e = E[ep]; f, w, q = e['images'][t, 0], e['images'][t, 1], e['q'][t]
        real = plan(f, w, q)
        row = dict(size=float(np.abs(motion(real)).max()))
        for key, same in (('same', True), ('diff', False)):
            ds = [d for d in donors(ep, t, same) if d[0] <= 5.0]
            if not ds:
                continue
            both, front_only, wrist_only = [], [], []
            for _, o, k in ds:
                fo, wo = E[o]['images'][k, 0], E[o]['images'][k, 1]
                both.append(np.abs(motion(plan(fo, wo, q)) - motion(real)).max())
                front_only.append(np.abs(motion(plan(fo, w, q)) - motion(real)).max())
                wrist_only.append(np.abs(motion(plan(f, wo, q)) - motion(real)).max())
            row[key], row[key + '_front'], row[key + '_wrist'] = float(np.mean(both)), float(np.mean(front_only)), float(np.mean(wrist_only))
        grey = np.full_like(f, 128)
        row['no_front'] = float(np.abs(motion(plan(grey, w, q)) - motion(real)).max())
        row['no_wrist'] = float(np.abs(motion(plan(f, grey, q)) - motion(real)).max())
        q2 = q.copy(); q2[:5] += np.array([4, 4, -4, 0, 0], np.float32)
        row['joints_4deg'] = float(np.abs(motion(plan(f, w, q2)) - motion(real)).max())
        rows.append(row)
    m = lambda k: (np.median([r[k] for r in rows if k in r]), sum(k in r for r in rows))
    print(f'\n{label}: {len(rows)} moments. The plan moves the arm {m("size")[0]:.2f} deg in 0.25 s (largest joint).')
    print('  How much that motion changes (deg, largest joint, median) when the pictures are replaced, joints kept:')
    print(f'    both pictures from ANOTHER TRY, SAME cube spot, similar arm pose:      {m("same")[0]:.2f}   (n={m("same")[1]})   <- the noise floor')
    print(f'    both pictures from another try, DIFFERENT cube spot, similar arm pose: {m("diff")[0]:.2f}   (n={m("diff")[1]})')
    print(f'      only the overhead picture swapped: same spot {m("same_front")[0]:.2f}, different spot {m("diff_front")[0]:.2f}')
    print(f'      only the wrist picture swapped:    same spot {m("same_wrist")[0]:.2f}, different spot {m("diff_wrist")[0]:.2f}')
    print(f'    overhead picture blanked to grey: {m("no_front")[0]:.2f}    wrist picture blanked: {m("no_wrist")[0]:.2f}    joints shifted by 4 deg: {m("joints_4deg")[0]:.2f}')
    return rows

rng = np.random.default_rng(0)
stuck = []
for s in stalls:
    if s['phase'] != 'before any grasp':
        continue
    for t in range(s['s0'] + 10, s['s1'], 30):
        stuck.append((s['ep'], t))
stuck_clean = [(ep, t) for ep, t in stuck if t < E[ep]['clean_until']]
by = {}
for s in stalls: by.setdefault(s['ep'], []).append((s['s0'], s['s1']))
moving = []
for ep, e in E.items():
    for t in range(30, e['clean_until'], 12):
        if not any(a <= t < b for a, b in by.get(ep, [])):
            moving.append((ep, t))
pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), min(n, len(xs)), replace=False))]
print(f'\nmoments available: stuck {len(stuck)} (of which the cube is certainly untouched: {len(stuck_clean)}), moving toward the cube {len(moving)}')
out = dict(moving=probe(pick(moving, 80), 'MOVING toward the cube (cube untouched)'),
           stuck_clean=probe(pick(stuck_clean, 80), 'STUCK, cube untouched'),
           stuck=probe(pick(stuck, 80), 'STUCK, all (some after a failed attempt)'))
pickle.dump(out, open('/private/tmp/claude-501/s/389715556332/scratchpad/stall_probe.pkl', 'wb'))
