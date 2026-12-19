import sys, glob, time; sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from live_imitation.model import FrozenDINOv2Small
O = './archive/side_quests/06_offline_learning_check/data/'; dev = torch.device('mps')
NAME = sys.argv[1]; m = np.load(O + f'{NAME}_meta.npz'); imgs = np.load(O + f'{NAME}_imgs.npy', mmap_mode='r'); epi, frame = m['episode'], m['frame']; N = len(epi)
enc = FrozenDINOv2Small(img_size=140).to(dev).eval(); F = np.lib.format.open_memmap(O + f'{NAME}_feats.npy', mode='w+', dtype=np.float16, shape=(N, 2, 384, 10, 10))
for i in range(N):
    with torch.inference_mode(): F[i] = enc.encode_views(torch.from_numpy(np.ascontiguousarray(imgs[i])).to(dev)).half().cpu().numpy()
F.flush()
R = '~/.cache/huggingface/lerobot/DANIELCARRERA/tolrad-' + NAME + '-v1/'
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(R + 'data/chunk-000/*.parquet'))]).sort_values('index')
acts = {int(e): np.stack(d['action'].values) for e, d in df.groupby('episode_index')}; poss = {int(e): np.stack(d['observation.state'].values) for e, d in df.groupby('episode_index')}
def at(a, pos):
    pos = max(pos, 0.0); lo = int(np.floor(pos)); fr = pos - lo; return a[lo] * (1 - fr) + a[min(lo + 1, len(a) - 1)] * fr
cmd = np.array([[at(acts[int(e)], f - 1.5 * k) for k in range(1, 6)] for e, f in zip(epi, frame)], np.float32)   # commands 50..250 ms ago
pos = np.array([[at(poss[int(e)], f - 1.5 * k) for k in range(1, 6)] for e, f in zip(epi, frame)], np.float32)   # joint positions 50..250 ms ago
np.savez(O + f'{NAME}_hist.npz', cmd=cmd, pos=pos); print('features', F.shape, 'history', cmd.shape, pos.shape)
