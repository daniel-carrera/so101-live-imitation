"""Frozen DINOv2 (ours), DINOv2 with registers, and DINOv3 on the same four full-size wrist snaps.
For each: how much every patch resembles the object's own patches, after taking away the model's average patch. Offline; needs no rig.
Needs timm, which the lerobot environment does not have: run with a Python that has torch + timm
(19 Dec 2026: a throwaway venv built on the lerobot environment's packages, plus `pip install timm`)."""
import sys
from pathlib import Path
import numpy as np, cv2, torch, timm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from live_imitation.model import FrozenDINOv2Small
V = REPO / "results/table/views"; OUT = Path(__file__).parent / "encoders_wrist.png"
SNAPS = sys.argv[1:] or ["cube_closer", "hexagon_near", "cube_in_jaws", "hexagon_in_jaws"]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def square(path):
    bgr = cv2.imread(str(path)); h, w = bgr.shape[:2]; x0 = (w - h) // 2; return cv2.cvtColor(bgr[:, x0:x0 + h], cv2.COLOR_BGR2RGB)
def obj_mask(rgb, blue):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = (((hsv[..., 1] > 90) & (hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 2] > 50)) if blue else ((hsv[..., 1] > 110) & (hsv[..., 0] <= 6) & (hsv[..., 2] > 90))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m); return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
def jaw_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); return (hsv[..., 1] > 110) & (hsv[..., 0] >= 9) & (hsv[..., 0] <= 16) & (hsv[..., 2] > 90)

def ours(size):
    enc = FrozenDINOv2Small(img_size=size, pretrained=True, use_hub=False).to(dev).eval()
    return lambda im: enc.encode_views(torch.from_numpy(im[None]).to(dev))[0].float().cpu().numpy().transpose(1, 2, 0)
def from_timm(name, size, patch):
    net = timm.create_model(name, pretrained=True, img_size=size, num_classes=0).to(dev).eval(); g = size // patch
    def run(im):
        x = ((torch.from_numpy(im[None]).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD).to(dev)
        t = net.forward_features(x)[0, net.num_prefix_tokens:]; assert t.shape[0] == g * g, t.shape
        return t.float().cpu().numpy().reshape(g, g, -1)
    return run
MODELS = [("DINOv2 ours", 140, 14, lambda: ours(140)),
          ("DINOv2 +reg", 140, 14, lambda: from_timm("vit_small_patch14_reg4_dinov2.lvd142m", 140, 14)),
          ("DINOv3", 160, 16, lambda: from_timm("vit_small_patch16_dinov3.lvd1689m", 160, 16)),
          ("DINOv2 ours", 224, 14, lambda: ours(224)),
          ("DINOv3", 224, 16, lambda: from_timm("vit_small_patch16_dinov3.lvd1689m", 224, 16))]
full = {n: square(V / f"{n}_wrist.png") for n in SNAPS}
fig, ax = plt.subplots(len(SNAPS), len(MODELS) + 1, figsize=(3.0 * (len(MODELS) + 1), 3.1 * len(SNAPS) + 0.7), squeeze=False); rows = []
for r, n in enumerate(SNAPS):
    ax[r, 0].imshow(cv2.resize(full[n], (224, 224), interpolation=cv2.INTER_AREA)); ax[r, 0].set_ylabel(n, fontsize=10); ax[r, 0].set_title("wrist snap", fontsize=10)
with torch.inference_mode():
    for c, (label, size, patch, make) in enumerate(MODELS):
        run = make(); g = size // patch
        ims = {n: cv2.resize(full[n], (size, size), interpolation=cv2.INTER_AREA) for n in SNAPS}; feats = {n: run(ims[n]) for n in SNAPS}
        # Centre first: take away the model's average patch over these pictures. DINOv3's patches all share a large common part,
        # so without this every patch resembles every other at 0.6-0.9 and the models cannot be compared.
        centre = np.concatenate([feats[n].reshape(-1, feats[n].shape[-1]) for n in SNAPS]).mean(axis=0)
        for r, n in enumerate(SNAPS):
            im = ims[n]; f = feats[n] - centre
            cov = cv2.resize(obj_mask(im, "hex" in n).astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)
            jw = cv2.resize(jaw_mask(im).astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)
            ref = f[cov > 0.5].mean(axis=0); sim = (f @ ref) / (np.linalg.norm(f, axis=-1) * np.linalg.norm(ref))
            jaw, table, edge = sim[jw > 0.6].mean(), sim[(cov < 0.01) & (jw < 0.05)].mean(), sim[cov > 0.5].mean()
            rows.append((n, label, size, g, g, jaw, table, edge))
            a = ax[r, c + 1]; h = a.imshow(sim, cmap="Blues", vmin=0, vmax=1, interpolation="nearest"); a.set_title(f"{label} {size} px, {g}x{g}\njaw {jaw:.2f}, table {table:.2f}", fontsize=9)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.suptitle("How much each patch resembles the object itself (darker = more alike). Lower jaw and table figures = the object stands out more.", fontsize=12)
fig.colorbar(h, ax=ax[:, 1:], shrink=0.5, label="similarity to the object's patches"); fig.savefig(OUT, dpi=105, bbox_inches="tight")
for x in rows: print("%-16s %-20s %3d px %2dx%-2d | jaw %.2f  table %.2f  object's own patches %.2f" % x)
