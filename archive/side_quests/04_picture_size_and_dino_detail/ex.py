import sys,json,io,base64; sys.path.insert(0,'.')
import numpy as np,torch
from PIL import Image
from live_imitation.model import FrozenDINOv2Small,LivePolicy,CURVE_DIM
from live_imitation.buffer import extract_human_chunks
R='./results/sessions/20261217_221423/'
def b64(a,scale=2,resample=Image.LANCZOS):
    im=Image.fromarray(a.astype(np.uint8)); im=im.resize((a.shape[1]*scale,a.shape[0]*scale),resample); f=io.BytesIO(); im.save(f,'PNG',optimize=True); return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
z=np.load(R+'ep_0005_y1.npz'); im=z['images']; Q=z['states']; A=z['actions']; h=z['human'].astype(int)
out={}
tA,tB=105,60
out['T']=int(len(im)); out['tA']=tA; out['tB']=tB
out['img']={k:b64(v) for k,v in {'A0':im[tA,0],'A1':im[tA,1],'B0':im[tB,0],'B1':im[tB,1]}.items()}
out['pix']=im[tA,1][100:103,60:63].tolist()
out['rows']=[{'t':int(t),'q':Q[t].round(2).tolist(),'a':A[t].round(2).tolist(),'h':int(h[t])} for t in (0,60,105,200,340,419)]
st=json.load(open(R+'stats.json')); out['stats']={k:np.round(st[k],2).tolist() for k in ('q_mean','q_std','c_mean','c_std')}
out['qn']=((Q[tA]-np.array(st['q_mean']))/np.array(st['q_std'])).round(2).tolist()
enc=FrozenDINOv2Small(img_size=140).eval()
ts=list(range(0,len(im),12))
with torch.inference_mode():
    F=enc.encode_views(torch.from_numpy(im[ts].reshape(-1,140,140,3))).float()   # (N*2,384,10,10)
    fA=enc.encode_views(torch.from_numpy(im[tA])).float(); fB=enc.encode_views(torch.from_numpy(im[tB])).float()
print('patch feats',fA.shape,'mean',float(fA.mean()),'std',float(fA.std()),'norm per patch',float(fA.norm(dim=1).mean()))
X=F.permute(0,2,3,1).reshape(-1,384).numpy(); mu=X.mean(0); U,S,Vt=np.linalg.svd(X-mu,full_matrices=False); out['pca_var']=(S[:3]**2/(S**2).sum()).round(3).tolist()
lo,hi=np.percentile((X-mu)@Vt[:3].T,[2,98],axis=0)
def pca(f): 
    p=((f.permute(1,2,0).numpy()-mu)@Vt[:3].T-lo)/(hi-lo); return (np.clip(p,0,1)*255)
for k,f in (('A0',fA[0]),('A1',fA[1]),('B0',fB[0]),('B1',fB[1])): out['img']['pca'+k]=b64(pca(f),28,Image.NEAREST)
# find cube patch in wrist view A: most orange-red patch in upper area (exclude jaws at bottom rows 8-9)
def orange(v):
    v=v.astype(float).reshape(10,14,10,14,3).mean((1,3)); return v[...,0]-v[...,2]
o=orange(im[tA,1]); o[8:]=-1e9; r,c=np.unravel_index(np.argmax(o),o.shape); out['query']=[int(r),int(c)]
qv=fA[1][:,r,c]; cos=lambda f: torch.nn.functional.cosine_similarity(f,qv[:,None,None],dim=0).numpy()
def heat(s):
    s=np.clip(s,0,1); a=np.zeros((10,10,3)); a[...,0]=20+235*s; a[...,1]=24+150*s**2; a[...,2]=60*(1-s)+20; return a
for k,f in (('A1',fA[1]),('B1',fB[1]),('A0',fA[0])): 
    s=cos(f); out['img']['sim'+k]=b64(heat(s),28,Image.NEAREST); out['sim'+k]=s.round(2).tolist()
out['vec']=qv[:12].numpy().round(2).tolist(); out['vecnorm']=round(float(qv.norm()),1)
# trained policy
ck=torch.load(R+'policy.pt',map_location='cpu',weights_only=False); print(type(ck), list(ck.keys())[:8] if isinstance(ck,dict) else '')
sd=ck['model_state_dict']
pol=LivePolicy(); pol.load_state_dict(sd); pol.eval()
cnt=lambda m: int(sum(p.numel() for p in m.parameters()))
out['params']={'dino':cnt(enc),'head':cnt(pol.spatial_head),'head_conv1':pol.spatial_head.conv[0].weight.numel(),'head_conv2':pol.spatial_head.conv[3].weight.numel(),'head_lin':cnt(pol.spatial_head.proj[0]),'den':cnt(pol.denoiser),'den_in':cnt(pol.denoiser.input_layer),'den_block':cnt(pol.denoiser.blocks[0]),'den_out':cnt(pol.denoiser.output_layer),'den_cond':cnt(pol.denoiser.condition)+64}
with torch.inference_mode():
    pa=fA[None]; zz=pol.spatial_head(pa)[0]; zb=pol.spatial_head(fB[None])[0]
    out['z']=zz[:12].numpy().round(2).tolist(); out['z_stats']=[round(float(zz.min()),2),round(float(zz.max()),2),round(float((zz.abs()>0.9).float().mean()),2)]; out['z_cos_AB']=round(float(torch.nn.functional.cosine_similarity(zz,zb,dim=0)),2)
    torch.manual_seed(0); nz=torch.randn(11,8,CURVE_DIM); plan=pol.predict_chunks(pa,torch.from_numpy(Q[tA])[None],nz)
    out['plan']=plan[0].numpy().round(2).tolist(); out['plan_spread']=round(float(plan.std(0).mean()),2)
    # denoise trace for elbow start (curve number index: start row 0, joint 2 -> flat index 2), candidate 0
    x=nz[0]; tr=[]; obs=torch.cat((pol.spatial_head(pa),(torch.from_numpy(Q[tA])[None]-pol.q_mean)/pol.q_std),1).expand(8,-1)
    for i,(sg,sc,pv,dr,sm) in enumerate(pol.coefficients):
        eps=pol.denoiser(obs,x,pol.times[i]); clean=((x-sc*eps)/sg).clamp(-8,8)
        coef=clean.view(8,3,6)*pol.c_std+pol.c_mean; tr.append({'level':9-i,'x':round(float(x[0,2]),2),'guess_deg':round(float(coef[0,0,2]),1),'signal':round(sg,3),'noise':round(sc,3)})
        if sm: eps=(x-sg*clean)/sc; x=pv*clean+dr*eps+sm*nz[i+1]
    out['trace']=tr
out['A_next']=A[tA:tA+5].round(2).tolist(); out['qA']=Q[tA].round(2).tolist()
# a real human chunk with motion for the loss example
idx,q,ch,ms=extract_human_chunks(Q,A,h); mv=np.abs(ch[:,4,2]-ch[:,0,2])*(ms.sum(1)==5); i=int(np.argmax(mv)); c5=torch.from_numpy(ch[i:i+1]); 
coef,cm=pol.fit_curve(c5,torch.ones(1,5)); dec=pol.decode_curve(coef)
out['chunk']={'tick':int(idx[i]),'elbow':ch[i,:,2].round(2).tolist(),'coef':coef[0,:,2].numpy().round(3).tolist(),'decoded':dec[0,:,2].numpy().round(2).tolist(),'norm':(((coef-pol.c_mean)/pol.c_std)[0,:,2]).numpy().round(2).tolist(),'cstd':pol.c_std[:,2].numpy().round(2).tolist(),'cmean':pol.c_mean[:,2].numpy().round(2).tolist()}
out['alpha']=[[round(float(a),3),round(float(b),3)] for a,b in zip(pol.sqrt_alpha,pol.sqrt_one_minus_alpha)]
out['n_human']=int(len(idx)); out['handback']=int((ms.sum(1)<5).sum())
json.dump(out,open('page/data.json','w')); print({k:(v if k!='img' else {a:len(b) for a,b in v.items()}) for k,v in out.items()})
