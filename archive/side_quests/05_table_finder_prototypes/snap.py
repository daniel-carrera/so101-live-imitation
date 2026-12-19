"""Save one overhead still at 640x480 and 1920x1080 under a label. Opens the overhead camera only; nothing moves."""
import sys, cv2, numpy as np
sys.path.insert(0, '.')
from live_imitation.cameras import discover_macos_cameras
label = sys.argv[1] if len(sys.argv) > 1 else 'scene'
out = './archive/side_quests/05_table_finder_prototypes/'
names, f, w = discover_macos_cameras()
cap = cv2.VideoCapture(f, cv2.CAP_AVFOUNDATION)
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
for res in [(640, 480), (1920, 1080)]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
    for _ in range(30): ok, bgr = cap.read()
    if not ok: print(res, 'no frame'); continue
    path = f'{out}{label}_{res[0]}.png'; cv2.imwrite(path, bgr)
    c, ids, _ = det.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    print(res, 'saved', path, '| tags seen:', sorted(ids.ravel().tolist()) if ids is not None else 'none')
cap.release()
