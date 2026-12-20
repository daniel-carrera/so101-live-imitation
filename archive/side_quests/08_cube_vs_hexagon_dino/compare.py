"""How does frozen DINOv2 see the orange cube and the blue hexagon, at 140 and at 280 pixels?
Reads the full-size snaps in results/table/views (scripts/snap_views.py). Offline; needs no rig."""
import sys
from pathlib import Path
import numpy as np, cv2, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from live_imitation.model import FrozenDINOv2Small

V = REPO / "results" / "table" / "views"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "cube_vs_hexagon.png"
SHOTS = ["cube_C2", "hexagon_C2", "cube_B3", "hexagon_B3"]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def square(name, view="front"):
    bgr = cv2.imread(str(V / f"{name}_{view}.png")); h, w = bgr.shape[:2]; x0 = (w - h) // 2
    return cv2.cvtColor(bgr[:, x0:x0 + h], cv2.COLOR_BGR2RGB)          # 480x480, the crop the live loop uses

def shrink(rgb, size):
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

full = {n: square(n) for n in ["empty"] + SHOTS}
# Where the object is: pixels that differ from the empty table, in the full-size picture.
def object_mask(name):
    d = np.abs(full[name].astype(int) - full["empty"].astype(int)).max(axis=2) > 45
    d = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); return lab == k
masks = {n: object_mask(n) for n in SHOTS}
hsv = cv2.cvtColor(full["empty"], cv2.COLOR_RGB2HSV)
arm = (hsv[..., 0] < 25) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)      # the orange arm at the bottom

def cover(mask, g):          # share of each patch covered, (g, g)
    return cv2.resize(mask.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA)

cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
res, feats = {}, {}
for size in (140, 280):
    enc = FrozenDINOv2Small(img_size=size, pretrained=True, use_hub=False).to(dev).eval(); g = size // 14
    with torch.inference_mode():
        f = {n: enc.encode_views(torch.from_numpy(shrink(full[n], size)[None]).to(dev))[0].float().cpu().numpy().transpose(1, 2, 0) for n in full}   # (g, g, 384)
    feats[size] = f
    armc = cover(arm, g); arm_vec = f["empty"][armc > 0.5].mean(axis=0) if (armc > 0.5).any() else f["empty"][np.unravel_index(armc.argmax(), armc.shape)]
    for n in SHOTS:
        c = cover(masks[n], g); ys, xs = np.nonzero(masks[n])
        change = 1 - (f[n] * f["empty"]).sum(-1) / (np.linalg.norm(f[n], axis=-1) * np.linalg.norm(f["empty"], axis=-1))   # per patch, against the empty table
        on = c > 0.10; near = cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); far = ~near
        best = np.unravel_index(c.argmax(), c.shape); table_vec = f[n][far & (cover(arm, g) < 0.05)].mean(axis=0)
        res[size, n] = dict(px=np.sqrt(masks[n].sum()) * size / 480, most=float(c.max()), n_on=int(on.sum()), n_half=int((c > 0.5).sum()),
                            peak=float(change[on].max()), floor=float(np.median(change[far])), floor95=float(np.percentile(change[far], 95)),
                            leak=int((change[far] > 0.5 * change[on].max()).sum()), n_far=int(far.sum()),
                            sim_arm=cos(f[n][best], arm_vec), sim_table=cos(f[n][best], table_vec), change=change, best=best)
    for obj in ("cube", "hexagon"):       # the signal that says WHERE the object is: C2 picture against B3 picture
        a, b = f[f"{obj}_C2"], f[f"{obj}_B3"]
        res[size, obj, "move"] = float(np.linalg.norm(a - b) / np.linalg.norm(a - f["empty"] + 1e-9)), float(np.linalg.norm(a - b)), float(np.linalg.norm(f["cube_C2"] - f["hexagon_C2"]))
    del enc

print("OVERHEAD CAMERA (the wrist camera does not see the object from Home)")
for size in (140, 280):
    print(f"\n{size} px picture, {size//14}x{size//14} patches of 14 px")
    for n in SHOTS:
        r = res[size, n]
        print(f"  {n:11s}: object {r['px']:.1f} px across | patches touched {r['n_on']}, more than half covered {r['n_half']}, best-covered patch is {100*r['most']:.0f}% object"
              f" | change vs empty table at the object {r['peak']:.3f}; elsewhere median {r['floor']:.3f}, 95th pct {r['floor95']:.3f} -> {r['peak']/max(r['floor95'],1e-6):.1f}x"
              f" | similarity of the object's patch to the arm {r['sim_arm']:.2f}, to the table {r['sim_table']:.2f}")
    for obj in ("cube", "hexagon"):
        print(f"  {obj}: moving it C2 -> B3 changes the whole feature map by {res[size,obj,'move'][1]:.1f} (swapping cube for hexagon at C2 changes it by {res[size,obj,'move'][2]:.1f})")

# Picture: what goes in, and where DINOv2's features change against the empty table.
ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aaef0", "#257de0", "#0e3d7e"])
fig, ax = plt.subplots(4, 4, figsize=(11, 11.6))
vmax = max(res[s, n]["peak"] for s in (140, 280) for n in SHOTS)
for j, n in enumerate(SHOTS):
    for i, size in enumerate((140, 280)):
        g = size // 14; r = res[size, n]
        a = ax[2 * i, j]; a.imshow(shrink(full[n], size), interpolation="nearest", extent=(0, g, g, 0))
        a.set_xticks(np.arange(0, g + 1), minor=True); a.set_yticks(np.arange(0, g + 1), minor=True); a.grid(which="minor", color="#00000022", lw=0.5)
        a.set_title(f"{n.replace('_', ' on ')}   {size} px", loc="left", fontsize=10)
        b = ax[2 * i + 1, j]; im = b.imshow(r["change"], cmap=ramp, vmin=0, vmax=vmax, interpolation="nearest", extent=(0, g, g, 0))
        b.set_title(f"feature change: {r['peak']:.2f} at the object", loc="left", fontsize=9, color="#444")
        for q in (a, b):
            q.set_xticks([]); q.set_yticks([]); q.tick_params(which="minor", length=0)
            for s in q.spines.values(): s.set_color("#bbbbbb")
fig.suptitle("What DINOv2 is given (overhead camera) and where its features change, per 14-pixel patch", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 0.975))
cb = fig.colorbar(im, cax=fig.add_axes([0.30, 0.04, 0.40, 0.012]), orientation="horizontal"); cb.set_label("change in the patch's features (0 = same as the empty table)", fontsize=9); cb.outline.set_visible(False)
fig.savefig(OUT, dpi=110); print("\nsaved", OUT)
