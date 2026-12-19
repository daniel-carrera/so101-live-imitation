import sys,json,base64; sys.path.insert(0,'.')
import numpy as np,torch
from live_imitation.model import FrozenDINOv2Small
R='./results/sessions/20261217_221423/'
z=np.load(R+'ep_0005_y1.npz'); im=z['images']; d=json.load(open('page/data.json'))
enc=FrozenDINOv2Small(img_size=140).eval()
with torch.inference_mode(): f=enc.encode_views(torch.from_numpy(np.stack([im[105,0],im[105,1],im[60,0],im[60,1]]))).float()
v=f.permute(0,2,3,1).reshape(400,384); v=v/v.norm(dim=1,keepdim=True); q=(v/v.abs().max(dim=1,keepdim=True).values*127).round().to(torch.int8).numpy()
d['feat']=base64.b64encode(q.tobytes()).decode()
vq=torch.from_numpy(q).float(); vq=vq/vq.norm(dim=1,keepdim=True); print('max cosine error from 8-bit storage',float(((v@v.T)-(vq@vq.T)).abs().max()))
for k in ('simA1','simB1','simA0'): d.pop(k,None); d['img'].pop(k,None)
import re
def rnd(o): 
    if isinstance(o,float): return round(o,3)
    if isinstance(o,list): return [rnd(x) for x in o]
    if isinstance(o,dict): return {k:rnd(x) for k,x in o.items()}
    return o
json.dump(rnd(d),open('page/data.json','w'),separators=(',',':')); import os; print(os.path.getsize('page/data.json'))
