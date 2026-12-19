import sys,glob,time; sys.path.insert(0,'.'); sys.path.insert(0,'./archive/side_quests/02_curve_output')
import numpy as np,torch
from live_imitation.buffer import extract_human_chunks
from live_imitation.model import FrozenDINOv2Small,LivePolicy as New
from old_model import LivePolicy as Old
S='./results/sessions/20261216_225010/'; STEPS=int(sys.argv[1]) if len(sys.argv)>1 else 8000
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval()
def feats(imgs):
    out=[]
    with torch.inference_mode():
        for im in imgs: out.append(enc.encode_views(torch.from_numpy(im).to(dev)).half())
    return torch.stack(out)
eps={}
for f in sorted(glob.glob(S+'ep_*.npz')):
    z=np.load(f); eps[int(z['episode_id'])]={k:z[k] for k in z.files}
tr=[i for i,e in eps.items() if e['outcome_y']==1 and i<=22]; te=[i for i in eps if i>=23]
t0=time.time(); D={}
for i in tr+te:
    e=eps[i]; idx,q,ch,ms=extract_human_chunks(e['states'],e['actions'],e['human'])
    D[i]=(feats(e['images'][idx]) if len(idx) else None,torch.from_numpy(q).to(dev),torch.from_numpy(ch).to(dev),torch.from_numpy(ms).to(dev))
print('encoded',sum(len(D[i][1]) for i in D),'frames in',round(time.time()-t0),'s; train eps',tr,'test eps',te)
cat=lambda ids,j: torch.cat([D[i][j] for i in ids if D[i][0] is not None])
P,Q,C,M=(cat(tr,j) for j in range(4)); first2=tr[:2]; q2,c2,m2=(cat(first2,j).float().cpu().numpy() for j in (1,2,3))
res={}
for name,cls in (('old 30-number',Old),('new curve',New)):
    torch.manual_seed(0); pol=cls().to(dev)
    if name.startswith('old'): pol.lock_normalization(q2,c2[:,0])
    else: pol.lock_normalization(q2,c2,m2)
    opt=torch.optim.Adam(pol.parameters(),lr=3e-4); t0=time.time(); ema=None
    for s in range(STEPS):
        ix=torch.randint(0,len(P),(256,),device=dev); loss=pol.ddpm_loss(P[ix],Q[ix],C[ix],M[ix]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if s%200==0: l=float(loss); ema=l if ema is None else .9*ema+.1*l
    pol.eval(); print(name,'trained',STEPS,'steps in',round(time.time()-t0),'s, loss ema',round(ema,5))
    # A. accuracy + in-plan zigzag on held-out human chunks (full mask only)
    Pt,Qt,Ct,Mt=(cat(te,j) for j in range(4)); full=(Mt.sum(1)==5).nonzero()[:,0]; err=[];rv1=[];rv3=[];spd=[];spread=[]
    torch.manual_seed(1)
    for n in full[::3].tolist():
        pr=pol.predict_chunks(Pt[n:n+1],Qt[n:n+1]).cpu().numpy(); tg=Ct[n].cpu().numpy(); p=pr[0,:,:5]
        err.append(abs(p-tg[:,:5]).mean(1)); d=np.diff(p,axis=0); f=(d[1:]*d[:-1]<0); m=np.minimum(abs(d[1:]),abs(d[:-1]))
        rv1.append((f&(m>.1)).sum()); rv3.append((f&(m>.3)).sum()); spd.append(abs((p[4]-p[0])-(tg[4,:5]-tg[0,:5])).mean()); spread.append(pr[:,:,:5].std(0).mean())
    res[name]=dict(n=len(err),err_by_slot=np.mean(err,0).round(2),turns_per_plan_gt_01=round(float(np.mean(rv1)),2),turns_gt_03=round(float(np.mean(rv3)),2),travel_err_deg=round(float(np.mean(spd)),2),candidate_spread=round(float(np.mean(spread)),2))
    # B. stitched raw commands on held-out network-driven stretches (logged observations)
    R1=R3=N=0; seam=[]
    for i in te:
        e=eps[i]; h=e['human'].astype(int); c=np.flatnonzero(np.diff(h))+1
        for a,b in zip(np.r_[0,c],np.r_[c,len(h)]):
            if h[a] or b-a<30: continue
            cmd=[e['actions'][a,:5]]
            for t in range(a,b-4,4):
                with torch.inference_mode(): pt=enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0)
                pr=pol.predict_chunks(pt,torch.from_numpy(e['states'][t]).to(dev)[None]).cpu().numpy()[0,:,:5]
                seam.append(abs(pr[0]-cmd[-1]).mean()); cmd+=list(pr[1:])
            A=np.array(cmd); d=np.diff(A,axis=0); f=(d[1:]*d[:-1]<0); m=np.minimum(abs(d[1:]),abs(d[:-1])); R1+=(f&(m>.1)).sum(); R3+=(f&(m>.3)).sum(); N+=len(A)
    res[name].update(stitched_rev_per_s_gt_01=round(R1/N*20,2),stitched_rev_per_s_gt_03=round(R3/N*20,2),ticks=N,seam_gap_mean=round(float(np.mean(seam)),2))
for k,v in res.items(): print(k,v)
