import cv2, numpy as np, glob
print(cv2.__version__, hasattr(cv2,'aruco'))
z=np.load(glob.glob('./results/sessions/20261217_221423/ep_0005_y*.npz')[0]); im=z['images'][20,0]
for up in (1,3,4):
    g=cv2.cvtColor(cv2.resize(im,None,fx=up,fy=up,interpolation=cv2.INTER_CUBIC),cv2.COLOR_RGB2GRAY)
    for name in ['DICT_4X4_50','DICT_5X5_50','DICT_6X6_50','DICT_APRILTAG_16h5','DICT_APRILTAG_25h9','DICT_APRILTAG_36h11','DICT_ARUCO_ORIGINAL']:
        d=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,name)))
        c,ids,_=d.detectMarkers(g)
        if ids is not None: print('up',up,name,ids.ravel(),[np.round(x[0]/up,1).tolist() for x in c])
