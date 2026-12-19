import sys, json, cv2, numpy as np
out='./archive/side_quests/05_table_finder_prototypes/'
ref_name, scene_name, res = sys.argv[1], sys.argv[2], sys.argv[3]
geo=json.load(open('../so101-tolerance-radius/config/table_geometry.json'))
det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
def table(im):
    c,ids,_=det.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)); px={int(i):x[0] for i,x in zip(ids.ravel(),c)}
    P=np.concatenate([px[0],px[1]]); M=np.concatenate([np.float32(geo['tags'][k]['corners']) for k in ('0','1')])
    H,_=cv2.findHomography(P,M,0); r=cv2.perspectiveTransform(P[None],H)[0]-M
    return H, float(np.sqrt((r**2).sum(1).mean())), px
ref=cv2.imread(f'{out}{ref_name}_{res}.png'); im=cv2.imread(f'{out}{scene_name}_{res}.png')
H,fit,px=table(im); Hr,fitr,pxr=table(ref)
shift=max(float(np.abs(px[k]-pxr[k]).max()) for k in (0,1)); print('fit mm scene',round(fit,2),'ref',round(fitr,2),'| tag corner shift between stills px',round(shift,2))
s=int(res)/640
a=cv2.GaussianBlur(ref,(0,0),1.5*s).astype(np.int16); b=cv2.GaussianBlur(im,(0,0),1.5*s).astype(np.int16)
d=np.abs(a-b).max(2)
# chroma change: ignore pure darkening (shadows) unless strong
la=cv2.cvtColor(ref,cv2.COLOR_BGR2LAB).astype(np.int16); lb=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.int16)
dc=np.hypot(la[...,1]-lb[...,1],la[...,2]-lb[...,2]); dl=np.abs(la[...,0]-lb[...,0])
mask=((dc>12)|(dl>60)).astype(np.uint8)*255
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(5*s)|1,int(5*s)|1)); mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k,iterations=2)
n,lab,st,cen=cv2.connectedComponentsWithStats(mask)
f=lambda q: cv2.perspectiveTransform(np.float32([[q]]),H)[0][0]
vis=im.copy(); items=[]
for j in range(1,n):
    if st[j,4] < 150*s*s: continue
    m=(lab==j).astype(np.uint8); cnt=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
    ys,xs=np.nonzero(m); yb=ys.max(); xb=xs[ys>=yb-2*s].mean()          # nearest-camera edge = touches the table
    cm=f(cen[j]); bm=f((xb,yb)); col=im[m>0].mean(0)[::-1].astype(int).tolist()
    hull=cv2.convexHull(cnt)[:,0,:].astype(np.float32); hm=cv2.perspectiveTransform(hull[None],H)[0]
    items.append((st[j,4],cm,bm,col,hm.min(0),hm.max(0)))
    cv2.drawContours(vis,[cnt],-1,(0,255,0),max(1,int(s))); cv2.circle(vis,(int(xb),int(yb)),int(3*s),(255,0,255),-1)
    cv2.putText(vis,f'{len(items)}',(int(st[j,0]),int(st[j,1]-4*s)),cv2.FONT_HERSHEY_SIMPLEX,0.5*s,(0,0,255),max(1,int(1.5*s)))
for i,(ar,cm,bm,col,lo,hi) in enumerate(items,1):
    print(f'object {i}: area {ar} px | centre ({cm[0]:.0f},{cm[1]:.0f}) mm | near edge ({bm[0]:.0f},{bm[1]:.0f}) mm | footprint span {hi[0]-lo[0]:.0f} x {hi[1]-lo[1]:.0f} mm | colour RGB {col}')
# grid outline
g=geo['grid']; Hi=np.linalg.inv(H); W=g['cols']*g['cell_mm']; Hh=g['rows']*g['cell_mm']
for x in np.arange(0,W+1,g['cell_mm']):
    p=cv2.perspectiveTransform(np.float32([[[x,0],[x,Hh]]]),Hi)[0].astype(int); cv2.line(vis,tuple(map(int,p[0])),tuple(map(int,p[1])),(200,160,0),max(1,int(s/2)))
for y in np.arange(0,Hh+1,g['cell_mm']):
    p=cv2.perspectiveTransform(np.float32([[[0,y],[W,y]]]),Hi)[0].astype(int); cv2.line(vis,tuple(map(int,p[0])),tuple(map(int,p[1])),(200,160,0),max(1,int(s/2)))
o=cv2.perspectiveTransform(np.float32([[[0,0],[50,0],[0,50]]]),Hi)[0].astype(int)
cv2.arrowedLine(vis,tuple(map(int,o[0])),tuple(map(int,o[1])),(0,0,255),max(1,int(2*s))); cv2.arrowedLine(vis,tuple(map(int,o[0])),tuple(map(int,o[2])),(255,0,0),max(1,int(2*s)))
cv2.imwrite(f'{out}found_{scene_name}_{res}.png',vis); cv2.imwrite(f'{out}mask_{scene_name}_{res}.png',mask)
