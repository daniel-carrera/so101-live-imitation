import sys,glob,time; sys.path.insert(0,'.'); sys.path.insert(0,'./archive/side_quests/03_last_command_input')
import numpy as np,torch
from live_imitation.buffer import extract_human_chunks
from live_imitation.model import FrozenDINOv2Small,LivePolicy as New,CURVE_DIM
from curve_model import LivePolicy as Old
S='./results/sessions/20261216_225010/'; STEPS=int(sys.argv[1]) if len(sys.argv)>1 else 8000
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); np.set_printoptions(precision=2,suppress=True,linewidth=170)
def feats(imgs):
    with torch.inference_mode(): return torch.stack([enc.encode_views(torch.from_numpy(im).to(dev)).half() for im in imgs])
eps={}
for f in sorted(glob.glob(S+'ep_*.npz')):
    z=np.load(f); eps[int(z['episode_id'])]={k:z[k] for k in z.files}
tr=[i for i,e in eps.items() if e['outcome_y']==1 and i<=22]; te=[i for i in eps if i>=23]; D={}
for i in tr+te:
    e=eps[i]; idx,q,ch,ms=extract_human_chunks(e['states'],e['actions'],e['human'])
    D[i]=(feats(e['images'][idx]) if len(idx) else None,torch.from_numpy(q).to(dev),torch.from_numpy(ch).to(dev),torch.from_numpy(ms).to(dev))
cat=lambda ids,j: torch.cat([D[i][j] for i in ids if D[i][0] is not None])
P,Q,C,M=(cat(tr,j) for j in range(4)); q2,c2,m2=(cat(tr[:2],j).float().cpu().numpy() for j in (1,2,3))
Pt,Qt,Ct,Mt=(cat(te,j) for j in range(4)); full=(Mt.sum(1)==5).nonzero()[:,0][::2]; g=torch.Generator().manual_seed(3); perm=full[torch.randperm(len(full),generator=g)]
# logged network-driven handoffs in test episodes
H=[]
for i in te:
    e=eps[i]; h=e['human'].astype(int); c=np.flatnonzero(np.diff(h))+1
    for a,b in zip(np.r_[0,c],np.r_[c,len(h)]):
        if h[a] or b-a<30: continue
        A=e['actions']; u=b
        while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
        for t in range(a+4,u-4,4): H.append((i,t))
Hp=feats(np.stack([eps[i]['images'][t] for i,t in H])); print('train chunks',len(P),'held-out chunks',len(full),'logged handoffs',len(H))
for name,cls in (('curve only',Old),('curve + last command',New)):
    new=name.endswith('command'); torch.manual_seed(0); pol=cls().to(dev); pol.lock_normalization(q2,c2,m2)
    opt=torch.optim.Adam(pol.parameters(),lr=3e-4); t0=time.time()
    for s in range(STEPS):
        ix=torch.randint(0,len(P),(256,),device=dev); loss=pol.ddpm_loss(P[ix],Q[ix],C[ix],M[ix]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    pol.eval(); torch.manual_seed(1); nz=torch.randn(11,8,CURVE_DIM,device=dev)
    def pred(p,q,c):
        with torch.inference_mode():
            return (pol.predict_chunks(p,q,nz,last_cmd=c) if new else pol.predict_chunks(p,q,nz))[0,:,:5].cpu().numpy()
    err=[];trav=[];ons=[];dimg=[];dcmd=[];tmag=[]
    for n,m in zip(full.tolist(),perm.tolist()):
        tg=Ct[n].cpu().numpy()[:,:5]; q=Qt[n:n+1]; c=Ct[n:n+1,0]; p=pred(Pt[n:n+1],q,c)
        err.append(abs(p-tg).mean(1)); te_=abs((p[4]-p[0])-(tg[4]-tg[0])); trav.append(te_.mean()); tmag.append(abs(tg[4]-tg[0]).mean())
        lag=abs(tg[0]-q.cpu().numpy()[0,:5]).max()
        if lag<1.0 and abs(tg[4]-tg[0]).max()>3.0: ons.append((te_.max(),abs(tg[4]-tg[0]).max(),abs(p[4]-p[0])[np.argmax(abs(tg[4]-tg[0]))]))
        p2=pred(Pt[m:m+1],q,c); dimg.append(abs(p2[4]-p[4]).mean())
        if new: dcmd.append(abs(pred(Pt[n:n+1],q,c+2.0)[1]-p[1]).mean()/2.0)
    gap=[];rev=0;tot=0;big=0
    for k,(i,t) in enumerate(H):
        e=eps[i]; A=e['actions']; p=pred(Hp[k:k+1],torch.from_numpy(e['states'][t]).to(dev)[None],torch.from_numpy(A[t]).to(dev)[None])
        gap.append(abs(p[0]-A[t,:5])); sp=A[t,:5]-A[t-1,:5]; sn=p[1]-A[t,:5]; r=(sp*sn<0)&(np.minimum(abs(sp),abs(sn))>.3); rev+=r.sum(); tot+=5
    ons=np.array(ons)
    print('=====',name,'| trained',STEPS,'steps in',round(time.time()-t0),'s, last loss',round(float(loss),4))
    print('held-out error by slot',np.mean(err,0),'| travel error',round(float(np.mean(trav)),2),'(typical travel',round(float(np.mean(tmag)),2),')')
    print('starts from rest (n=%d): demo moved %.1f deg, network moved %.1f deg, error %.1f'%(len(ons),ons[:,1].mean(),ons[:,2].mean(),ons[:,0].mean()))
    print('image swapped for another moment: plan end point shifts by',round(float(np.mean(dimg)),2),'deg', '| d(first sent command)/d(last command)',round(float(np.mean(dcmd)),2) if new else '-')
    print('logged handoffs: |slot0 - last command| per joint',np.mean(gap,0),'median all',round(float(np.median(gap)),2),'| share of joint-handoffs that reverse >0.3 deg',round(rev/tot,3))
