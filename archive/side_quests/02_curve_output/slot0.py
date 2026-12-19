import sys; sys.path.insert(0,'.')
import numpy as np,glob,torch
from live_imitation.model import FrozenDINOv2Small,LivePolicy
S='./results/sessions/20261217_200454/'
eps={int(f.split('ep_')[1][:4]):{k:v for k,v in np.load(f).items()} for f in sorted(glob.glob(S+'ep_*.npz'))}
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
def autos(e):
    for a,b in segs(e['human'].astype(int)):
        if e['human'][a]: continue
        A=e['actions']; u=b
        while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
        if u-a>=13: yield a,u
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); pol=LivePolicy().to(dev).eval()
pol.load_state_dict(torch.load(S+'policy.pt',map_location=dev,weights_only=True)['model_state_dict'])
torch.manual_seed(0); nz=torch.randn(11,8,30,device=dev)
D=[];L=[];fid=[];mv=[];ex=[]
for i,e in eps.items():
    if i<3: continue
    for a,b in autos(e):
        for t in range(a+4,b-4,4):
            with torch.inference_mode():
                p=enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0)
                c=pol.predict_chunks(p,torch.from_numpy(e['states'][t]).to(dev)[None],nz).cpu().numpy()
            A=e['actions']; m=c.mean(0)
            D.append((m[0]-A[t])[:5]); L.append((e['states'][t]-A[t])[:5]); mv.append((A[t]-A[t-3])[:5]); fid.append(np.abs(c[:,1]-A[t+1]).min(0)[:5])
            if len(ex)<4 and abs(A[t,2]-A[t-3,2])>3: ex.append((i,t,A[t-3:t+1,2].round(1),round(float(e['states'][t,2]),1),m[:,2].round(1),A[t+1:t+5,2].round(1)))
D,L,mv,fid=map(np.array,(D,L,mv,fid)); np.set_printoptions(precision=2,suppress=True)
print('handoffs',len(D)); print('joints pan lift elbow wflex wroll')
print('|slot0 - last cmd| median',np.median(abs(D),0),'p90',np.percentile(abs(D),90,axis=0))
print('|arm - last cmd| median',np.median(abs(L),0))
print('replay check: best-candidate |slot1 - logged next cmd| median',np.median(fid,0))
mo=abs(mv)>1.0
print('while moving (>1 deg over 3 ticks): n per joint',mo.sum(0),'share where slot0 is behind last cmd',[round(float(((D[:,j]*np.sign(mv[:,j]))[mo[:,j]]<0).mean()),2) for j in range(5)],'median signed gap along motion',[round(float(np.median((D[:,j]*np.sign(mv[:,j]))[mo[:,j]])),2) for j in range(5)],'arm lag along motion',[round(float(np.median((L[:,j]*np.sign(mv[:,j]))[mo[:,j]])),2) for j in range(5)])
print('corr slot0-gap vs arm-gap',[round(float(np.corrcoef(D[:,j],L[:,j])[0,1]),2) for j in range(5)],'slope',[round(float(np.polyfit(L[:,j],D[:,j],1)[0]),2) for j in range(5)])
for x in ex: print('elbow example ep,tick',x[0],x[1],'| prev plan sent',x[2],'| arm at',x[3],'| new plan slots 0-4',x[4],'| actually sent next',x[5])
