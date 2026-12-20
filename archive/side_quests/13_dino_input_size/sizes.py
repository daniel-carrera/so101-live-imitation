"""What does frozen DINOv2 pick out of the WRIST view at 140, 224 and 280 pixels?
Three recorded wrist frames from one evaluation try. Recordings are stored at 140 only, so 224 and 280 are the
same pixels enlarged: this shows what a finer patch grid alone does, not what a sharper picture would.
(The full-size wrist snaps in results/table/views were taken at Home, where the cube is not in the wrist view.)
Offline; needs no rig."""
import sys, glob
from pathlib import Path
import numpy as np, cv2, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.model import FrozenDINOv2Small
V = REPO / "results/table/views"; OUT = Path(__file__).parent / "dino_sizes_wrist.png"
SIZES = (140, 224, 280); dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def square(path):
    bgr = cv2.imread(str(path)); h, w = bgr.shape[:2]; x0 = (w - h) // 2
    return cv2.cvtColor(bgr[:, x0:x0 + h], cv2.COLOR_BGR2RGB)            # the 480x480 crop the live loop uses

def cube_mask(rgb, blue=False):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (((hsv[..., 1] > 90) & (hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 2] > 50)) if blue else ((hsv[..., 1] > 110) & (hsv[..., 0] <= 6) & (hsv[..., 2] > 90))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); return lab == k

z = np.load(sorted(glob.glob(str(REPO / "results/sessions/20261219_204036/ep_*.npz")))[4]); W = z["images"][:, 1]    # evaluation try 5
rows = [("Cube far (2.0 s)", W[40], False), ("Cube halfway (4.0 s)", W[80], False), ("Cube just ahead of the jaws (5.25 s)", W[105], False)]

def jaw_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); return (hsv[..., 1] > 110) & (hsv[..., 0] >= 9) & (hsv[..., 0] <= 16) & (hsv[..., 2] > 90)
SNAPS = sys.argv[1:]            # e.g. cube_near cube_in_jaws: full-size wrist snaps, so larger sizes carry real extra detail
if SNAPS:
    rows = [(f"{n} (full-size snap)", square(V / f"{n}_wrist.png"), True) for n in SNAPS]; OUT = OUT.with_name("dino_sizes_wrist_fullsize.png")
fig, ax = plt.subplots(len(rows), 6, squeeze=False, figsize=(17, 3.1 * len(rows) + 0.6)); stats = []
for size in SIZES:
    enc = FrozenDINOv2Small(img_size=size, pretrained=True, use_hub=False).to(dev).eval(); g = size // 14; c = SIZES.index(size)
    for r, (name, src, real) in enumerate(rows):
        im = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA if src.shape[0] > size else cv2.INTER_CUBIC)
        with torch.inference_mode(): f = enc.encode_views(torch.from_numpy(im[None]).to(dev))[0].float().cpu().numpy().transpose(1, 2, 0)   # (g, g, 384)
        m = cube_mask(im, blue="hex" in name); cov = cv2.resize(m.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)
        inside = cov > 0.5; ref = f[inside].mean(axis=0) if inside.any() else f[np.unravel_index(cov.argmax(), cov.shape)]   # the average of the object's own patches: one patch alone made the figures swing from pose to pose
        sim = (f @ ref) / (np.linalg.norm(f, axis=-1) * np.linalg.norm(ref))
        jc = cv2.resize(jaw_mask(im).astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) > 0.6; tb = (cov < 0.01) & ~(cv2.resize(jaw_mask(im).astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) > 0.05)
        ys, xs = np.nonzero(m); stats.append((name, size, int(np.ptp(xs)) + 1, int((cov > 0.1).sum()), int((cov > 0.5).sum()), float(sim[jc].mean()) if jc.any() else float("nan"), float(sim[tb].mean())))
        a = ax[r, c]; a.imshow(im, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{size} px" + ("" if size == 140 or real else ", same pixels enlarged"), fontsize=10)
        if c == 0: a.set_ylabel(name, fontsize=10)
        b = ax[r, c + 3]; h = b.imshow(sim, cmap="Blues", vmin=0, vmax=1, interpolation="nearest"); b.set_xticks([]); b.set_yticks([])
        b.set_title(f"{g}x{g} grid, cube on {int((cov > 0.1).sum())}", fontsize=10)
fig.suptitle("Wrist view at 140, 224 and 280: the picture DINOv2 gets (left) and how much each patch resembles the object itself (right, darker = more alike)", fontsize=12)
fig.colorbar(h, ax=ax[:, 3:], shrink=0.6, label="similarity to the object's patches"); fig.savefig(OUT, dpi=110, bbox_inches="tight")
for s in stats: print("%-38s %3d px: cube %3d px wide, on %2d patches, fills over half of %2d | jaw patches resemble the cube %.2f, table %.2f" % s)
