import sys; sys.path.insert(0,'.')
import numpy as np,glob,torch
from live_imitation.model import FrozenDINOv2Small,LivePolicy
S='./results/sessions/20261216_221252/'
eps={int(f.split('ep_')[1][:4]):{k:v for k,v in np.load(f).items()} for f in sorted(glob.glob(S+'ep_*.npz'))}
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
# find SYNC ticks (constant cmd before takeover) -> trim; find true phase by best alignment later
cnt=np.zeros(4); 
def autos(e):
    for a,b in segs(e['human'].astype(int)):
        if e['human'][a]: continue
        A=e['actions']; u=b
        while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
        if u-a>=13: yield a,u
med=[[],[],[],[]]
for i,e in eps.items():
    if i<3: continue
    for a,b in autos(e):
        A=e['actions'][a:b,:5]; d=np.diff(A,axis=0)   # d[k] = step into tick a+k+1; bootstrap at a, slot1 at a+1 -> k%4==0 seam
        for k in range(1,len(d)):
            cnt[k%4]+=((d[k]*d[k-1]<0)&(np.minimum(abs(d[k]),abs(d[k-1]))>.1)).sum()
        for k in range(len(d)): med[k%4]+=list(abs(d[k]))
print('reversal share by phase',(cnt/cnt.sum()).round(3),'median step',[round(float(np.median(m)),2) for m in med])
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); pol=LivePolicy().to(dev).eval()
pol.load_state_dict(torch.load(S+'policy.pt',map_location=dev,weights_only=True)['model_state_dict'])
torch.manual_seed(0); nz=torch.randn(11,8,30,device=dev)
def feat(e,t):
    with torch.inference_mode(): return enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0)
def pred(p,q):
    with torch.inference_mode(): return pol.predict_chunks(p,torch.from_numpy(q.astype(np.float32)).to(dev)[None],nz).mean(0).cpu().numpy()
D=[];L=[];M=[];act=[];G=[];GI=[]; methods=('raw','half','decay'); out={m:[] for m in methods}; dev_={m:[] for m in methods}
for i in range(7,13):
    e=eps[i]
    for a,b in autos(e):
        o={m:[] for m in methods}; prevp=None
        for t in range(a,b-4,4):
            p=feat(e,t); q=e['states'][t]; c=pred(p,q)
            if t>a:
                D.append(c[0,:5]-e['actions'][t,:5]); L.append((e['actions'][t]-q)[:5]); M.append((e['actions'][t]-e['actions'][t-3])[:5]); act.append(abs(c[1]-e['actions'][t+1])[:5])
                if len(D)%4==0:
                    g=[]
                    for j in range(5):
                        dq=np.zeros(6,np.float32); dq[j]=2
                        g.append((pred(p,q+dq)[1,j]-pred(p,q-dq)[1,j])/4)
                    G.append(g)
                # same q, previous image; same image, previous q -> what moves the plan?
                GI.append([abs(pred(prevp,q)[1]-c[1])[:5].mean(),abs(pred(p,e['states'][t-4])[1]-c[1])[:5].mean()])
            prevp=p
            for m in methods:
                anc=o[m][-1] if o[m] else e['actions'][t]; r=c[1:].copy()
                if m=='half': r[0]=.5*anc+.5*r[0]
                if m=='decay': r=r+np.array([.75,.5,.25,0])[:,None]*(anc-c[0])
                dev_[m].append(abs(r-c[1:])[:,:5].mean()); o[m]+=list(r)
        for m in methods: out[m].append(np.array(o[m])[:,:5])
D,L,M=map(np.array,(D,L,M))
print('queries',len(D),'replay vs live slot1 median diff',np.median(act,0).round(2))
print('same-tick disagreement |new slot0 - command just sent| median',np.median(abs(D),0).round(2),'p95',np.percentile(abs(D),95,axis=0).round(2),'mean signed',D.mean(0).round(2))
for j,n in enumerate(['pan','lift','elbow','wflex','wroll']):
    mv=abs(M[:,j])>1
    print(n,'corr(D, cmd-pos gap)',np.corrcoef(D[:,j],L[:,j])[0,1].round(2),'corr(D, recent motion)',np.corrcoef(D[:,j],M[:,j])[0,1].round(2),'when moving: pulls back',round(float((D[mv,j]*M[mv,j]<0).mean()),2),'n',mv.sum())
print('gain d(next command)/d(position) median',np.median(G,0).round(2))
print('plan change if only image swapped to previous / only position swapped',np.mean(GI,0).round(2))
def stat(Z):
    r3=r1=n=0;ac=[]
    for A in Z:
        d=np.diff(A,axis=0);f=d[1:]*d[:-1]<0;mn=np.minimum(abs(d[1:]),abs(d[:-1])); r3+=(f&(mn>.3)).sum(); r1+=(f&(mn>1)).sum(); n+=len(A); ac.append((np.diff(d,axis=0)**2).ravel())
    return dict(rev03=round(r3/n*20,1),rev1=round(r1/n*20,2),rms=round(float(np.sqrt(np.concatenate(ac).mean())),2))
for m in methods: print(m,stat(out[m]),'mean deviation from plan',round(float(np.mean(dev_[m])),2))
H=[e['actions'][a:b,:5] for i,e in eps.items() for a,b in segs(e['human'].astype(int)) if e['human'][a] and b-a>10]; print('your driving',stat(H))
A=[eps[i]['actions'][a:b,:5] for i in range(7,13) for a,b in autos(eps[i])]; print('live AUTO, same episodes',stat(A))
