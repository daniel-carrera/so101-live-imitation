import sys, time, numpy as np, torch
sys.path.insert(0, '.')
from live_imitation.model import FrozenDINOv2Small
dev = torch.device('mps')
def sync(): torch.mps.synchronize()
for size in [140, 182, 224, 280, 336]:
    for half in [False, True]:
        enc = FrozenDINOv2Small(img_size=size).to(dev).eval()
        if half: enc = enc.half()
        x = torch.randint(0, 255, (2, size, size, 3), dtype=torch.uint8, device=dev)
        try:
            for _ in range(15): enc.encode_views(x); sync()
            ts = []
            for _ in range(100):
                t = time.perf_counter(); y = enc.encode_views(x); sync(); ts.append((time.perf_counter()-t)*1e3)
            ts = np.array(ts)
            print(f"{size:4d} grid {size//14:2d}x{size//14:<2d} patches/view {(size//14)**2:4d} {'half ' if half else 'float'} median {np.median(ts):6.2f} ms  p95 {np.percentile(ts,95):6.2f}  max {ts.max():6.2f}  out {tuple(y.shape)}")
        except Exception as e:
            print(size, half, 'ERR', repr(e)[:200])
