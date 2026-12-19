import sys,glob,time; sys.path.insert(0,'.')
import numpy as np,torch,cv2
from live_imitation.buffer import extract_human_chunks
from live_imitation.model import FrozenDINOv2Small,LivePolicy,CURVE_DIM
S='./results/sessions/20261217_221423/'; STEPS=int(sys.argv[1]) if len(sys.argv)>1 else 6000
dev=torch.device('mps'); np.set_printoptions(precision=2,suppress=True,linewidth=170)
eps={}
for f in sorted(glob.glob(S+'ep_*.npz')):
    z=np.load(f); eps[int(z['episode_id'])]={k:z[k] for k in z.files}
E={i:extract_human_chunks(e['states'],e['actions'],e['human']) for i,e in eps.items()}
print('human-driven chunks per episode',{i:len(E[i][0]) for i in E})
def sync(): torch.mps.synchronize()
for size in (140,224,280):
    enc=FrozenDINOv2Small(img_size=size).to(dev).eval(); g=size//14
    def feats(imgs):
        out=[]
        for im in imgs:
            if size!=140: im=np.stack([cv2.resize(v,(size,size),interpolation=cv2.INTER_CUBIC) for v in im])
            with torch.inference_mode(): out.append(enc.encode_views(torch.from_numpy(im).to(dev)).half())
        return torch.stack(out)
    D={i:(feats(eps[i]['images'][E[i][0]]),)+tuple(torch.from_numpy(a).to(dev) for a in E[i][1:]) for i in E if len(E[i][0])}
    cat=lambda ids,j: torch.cat([D[i][j] for i in ids if i in D])
    q2,c2,m2=(cat([1,2],j).float().cpu().numpy() for j in (1,2,3))
    for hold in (1,2):
        tr=[i for i in D if i!=hold]; P,Q,C,M=(cat(tr,j) for j in range(4)); Pt,Qt,Ct,Mt=D[hold]
        torch.manual_seed(0); pol=LivePolicy(grid_size=g).to(dev); pol.lock_normalization(q2,c2,m2)
        opt=torch.optim.Adam(pol.parameters(),lr=3e-4); t0=time.time()
        for s in range(STEPS):
            ix=torch.randint(0,len(P),(256,),device=dev); loss=pol.ddpm_loss(P[ix],Q[ix],C[ix],M[ix]); opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(),10.0); opt.step()
        sync(); dt=time.time()-t0; pol.eval(); torch.manual_seed(1); nz=torch.randn(11,8,CURVE_DIM,device=dev)
        full=(Mt.sum(1)==5).nonzero()[:,0].tolist(); err=[]; grasp=[]
        for n in full:
            with torch.inference_mode(): p=pol.predict_chunks(Pt[n:n+1],Qt[n:n+1],nz)[0].float().cpu().numpy()
            tg=Ct[n].float().cpu().numpy(); e=abs(p-tg)[1:].mean(0); err.append(e)
            if abs(tg[4,5]-tg[0,5])>3.0: grasp.append(e)
        err=np.array(err); grasp=np.array(grasp)
        # full plan time on one live-style frame pair
        im=eps[hold]['images'][100]
        if size!=140: im=np.stack([cv2.resize(v,(size,size),interpolation=cv2.INTER_CUBIC) for v in im])
        x=torch.from_numpy(im).to(dev); q=Qt[:1]; ts=[]
        for k in range(60):
            t=time.perf_counter()
            with torch.inference_mode(): pol.predict_chunks(enc.encode_views(x).unsqueeze(0),q)
            sync(); ts.append((time.perf_counter()-t)*1e3)
        print(f'size {size} hold-out ep {hold}: train chunks {len(P)}, test chunks {len(full)} (gripper moving in {len(grasp)}) | {STEPS} steps at {STEPS/dt:.0f}/s, last loss {float(loss):.4f}')
        print('   error per joint, deg (pan lift elbow wflex wroll grip):',err.mean(0),'| arm joints mean',round(float(err[:,:5].mean()),2),'p90',round(float(np.percentile(err[:,:5].mean(1),90)),2))
        print('   while gripper is moving:',grasp.mean(0) if len(grasp) else '-','| arm joints mean',round(float(grasp[:,:5].mean()),2) if len(grasp) else '-')
        print(f'   full plan (encode + head + 10 denoise passes): median {np.median(ts[10:]):.1f} ms, max {np.max(ts[10:]):.1f}',flush=True)
