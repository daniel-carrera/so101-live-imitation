"""Turn the October LeRobot demonstrations into the examples the live script trains on.
One example every 3rd recorded frame (10 a second): the two pictures and the joint positions at that moment,
paired with the next five commands 50 ms apart (the 30-a-second commands are interpolated to that spacing)."""
import sys, glob, json, time
import numpy as np, pandas as pd, cv2
NAME = sys.argv[1]                       # clustered | spread
ROOT = f'~/.cache/huggingface/lerobot/DANIELCARRERA/tolrad-{NAME}-v1/'
OUT = './archive/side_quests/06_offline_learning_check/data/'
STRIDE, FPS, SLOTS = 3, 30.0, np.arange(5) * 1.5          # five commands, 50 ms apart = 1.5 recorded frames apart
ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(ROOT + 'meta/episodes/chunk-000/*.parquet'))]).sort_values('episode_index')
df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(ROOT + 'data/chunk-000/*.parquet'))]).sort_values('index')
place = {p['episode_index']: p for p in map(json.loads, open(f'../so101-tolerance-radius/data/recording/{NAME}_placements.jsonl'))}

def crop140(frame_bgr):                  # the live script's own steps: centre square, BGR->RGB, shrink to 140
    h, w = frame_bgr.shape[:2]; x0 = (w - h) // 2
    return cv2.resize(cv2.cvtColor(frame_bgr[:, x0:x0 + h], cv2.COLOR_BGR2RGB), (140, 140), interpolation=cv2.INTER_AREA)

rows = []                                # (episode, frame in episode)
Q, C = [], []
for e in ep.itertuples():
    d = df[df.episode_index == e.episode_index]; q = np.stack(d['observation.state'].values); a = np.stack(d['action'].values); n = len(d)
    for t in range(0, n - 6, STRIDE):
        pos = t + SLOTS; lo = np.floor(pos).astype(int); frac = (pos - lo)[:, None]
        rows.append((e.episode_index, t)); Q.append(q[t]); C.append(a[lo] * (1 - frac) + a[np.minimum(lo + 1, n - 1)] * frac)
rows = np.array(rows); N = len(rows)
imgs = np.lib.format.open_memmap(OUT + f'{NAME}_imgs.npy', mode='w+', dtype=np.uint8, shape=(N, 2, 140, 140, 3))
where = {(int(a), int(b)): i for i, (a, b) in enumerate(rows)}
t0 = time.time()
for cam_i, cam in enumerate(('front', 'wrist')):
    col = f'videos/observation.images.{cam}/'
    for file_i in sorted(ep[col + 'file_index'].unique()):
        eps = ep[ep[col + 'file_index'] == file_i].sort_values(col + 'from_timestamp')
        starts = [(int(round(r[col + 'from_timestamp'] * FPS)), int(r['episode_index']), int(r['length'])) for _, r in eps.iterrows()]
        cap = cv2.VideoCapture(ROOT + f'videos/observation.images.{cam}/chunk-000/file-{file_i:03d}.mp4'); f = 0; k = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            while k < len(starts) - 1 and f >= starts[k + 1][0]: k += 1
            i = where.get((starts[k][1], f - starts[k][0]))
            if i is not None: imgs[i, cam_i] = crop140(frame)
            f += 1
        assert f == sum(s[2] for s in starts), (cam, file_i, f)
imgs.flush()
cells = [place[int(e)]['cell'] for e in ep.episode_index]; xy = [[place[int(e)]['placed']['x_mm'], place[int(e)]['placed']['y_mm']] for e in ep.episode_index]
np.savez(OUT + f'{NAME}_meta.npz', episode=rows[:, 0], frame=rows[:, 1], q=np.array(Q, np.float32), chunk=np.array(C, np.float32),
         ep_ids=ep.episode_index.values, ep_cell=np.array(cells), ep_xy=np.array(xy, np.float32), ep_len=ep.length.values)
print(f'{NAME}: {len(ep)} demonstrations -> {N} examples in {time.time()-t0:.0f} s; pictures {imgs.shape}, joints {np.array(Q).shape}, next-five-commands {np.array(C).shape}')
