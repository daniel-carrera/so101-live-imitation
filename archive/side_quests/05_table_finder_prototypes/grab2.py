import sys, time, cv2, numpy as np
sys.path.insert(0, '.')
from live_imitation.cameras import discover_macos_cameras
names, f, w = discover_macos_cameras(); print(names, f, w)
cap = cv2.VideoCapture(f, cv2.CAP_AVFOUNDATION)
for res in [(640,480),(1920,1080)]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,res[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,res[1])
    for _ in range(25): ok, bgr = cap.read()
    print(res, ok, None if bgr is None else bgr.shape)
    if not ok: continue
    cv2.imwrite(f'./archive/side_quests/05_table_finder_prototypes/front_{res[0]}.png', bgr)
    d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    c, ids, _ = d.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is not None:
        for i, x in zip(ids.ravel(), c): print('  tag', i, 'corners', np.round(x[0],1).tolist(), 'side px', round(float(np.linalg.norm(x[0][0]-x[0][1])),1))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); m = cv2.inRange(hsv, (3,120,120), (18,255,255))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    for j in np.argsort(-st[1:,4])[:4]+1: print('  orange blob area', st[j,4], 'bbox', st[j,:4].tolist(), 'centre', np.round(cen[j],1).tolist())
cap.release()
