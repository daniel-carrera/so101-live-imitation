import sys, time, cv2, numpy as np
sys.path.insert(0, '.')
from live_imitation.cameras import discover_macos_cameras, DualCameraRig
names, f, w = discover_macos_cameras(); print(names, f, w)
rig = DualCameraRig(f, w); rig.start(); time.sleep(2.0)
fb, wb = rig.front.latest().raw_bgr, rig.wrist.latest().raw_bgr
rig.close()
print(fb.shape, wb.shape)
np.savez('live_raw.npz', front=fb, wrist=wb)
cv2.imwrite('live_raw.png', np.hstack([fb, wb]))
