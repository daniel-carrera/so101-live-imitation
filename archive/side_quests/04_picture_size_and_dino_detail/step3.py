import numpy as np, cv2, glob
f = glob.glob('./results/sessions/20261217_221423/ep_0005_y*.npz')[0]
im = np.load(f)['images']
print(im.shape, im.dtype)
ticks = [20, 105, 200, 330]
S = 280; pad = 10; left = 90; top = 70
cols = ['Overhead: what the network gets', 'Overhead: colours not reordered', 'Wrist: what the network gets', 'Wrist: colours not reordered']
W = left + 4*(S+pad); H = top + len(ticks)*(S+pad)
sheet = np.full((H, W, 3), 255, np.uint8)
for c, name in enumerate(cols):
    a, b = name.split(': ')
    x = left + c*(S+pad)
    cv2.putText(sheet, a, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20,20,20), 2, cv2.LINE_AA)
    cv2.putText(sheet, b, (x, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90,90,90), 1, cv2.LINE_AA)
for r, t in enumerate(ticks):
    y = top + r*(S+pad)
    cv2.putText(sheet, f'tick {t}', (8, y+S//2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20,20,20), 1, cv2.LINE_AA)
    cv2.putText(sheet, f'{t/20:.1f} s', (8, y+S//2+22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90,90,90), 1, cv2.LINE_AA)
    for v in range(2):
        rgb = im[t, v]
        for k, arr in enumerate([rgb, rgb[..., ::-1]]):
            big = cv2.resize(arr, (S, S), interpolation=cv2.INTER_NEAREST)
            x = left + (v*2+k)*(S+pad)
            sheet[y:y+S, x:x+S] = big
cv2.imwrite('step3_frames.png', cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
