import sys; sys.path.insert(0,'.')
import numpy as np,glob,torch
from live_imitation.robot import CHUNK_PROJECTION as P
J=['pan','lift','elbow','wflex','wroll','grip']
S='./results/sessions/20261216_211549/'
eps={int(f.split('ep_')[1][:4]):{k:v for k,v in np.load(f).items()} for f in sorted(glob.glob(S+'ep_*.npz'))}
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
e=eps[8]; print('ep8 wflex q',e['states'][2064:2092,3].round(1).tolist()); print('cmd',e['actions'][2064:2092,3].round(1).tolist())
e=eps[6]; print('ep6 lift q',e['states'][758:773,1].round(1).tolist()); print('cmd',e['actions'][758:773,1].round(1).tolist())
print('possible pushes: |cmd-q|>=T while q moves <1 deg over >=0.4s')
for T in (4,6,8):
  for i,e in eps.items():
    d=abs(e['actions']-e['states'])
    for j in range(5):
        m=np.r_[0,(d[:,j]>=T).astype(int),0]; st=np.flatnonzero(np.diff(m)==1); en=np.flatnonzero(np.diff(m)==-1)
        for a,b in zip(st,en):
            if b-a>=8:
                best=max(((w,np.ptp(e['states'][w:w+8,j])) for w in range(a,b-7)),key=lambda x:-x[1])
                if best[1]<1: print(T,'ep',i,J[j],a,b-1,'h',e['human'][a:b].mean().round(1),'err',d[a:b,j].mean().round(1),'min move',best[1].round(2))
from live_imitation.model import FrozenDINOv2Small,LivePolicy
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); pol=LivePolicy().to(dev).eval()
pol.load_state_dict(torch.load(S+'policy.pt',map_location=dev,weights_only=True)['model_state_dict'])
def q(e,t,nz=None):
    with torch.inference_mode():
        p=enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0)
        return pol.predict_chunks(p,torch.from_numpy(e['states'][t]).to(dev)[None],nz).cpu().numpy()
torch.manual_seed(0); fixed=torch.randn(11,8,30,device=dev)
def stats(A):
    A=np.array(A)[:,:5]; d=np.diff(A,axis=0); acc=np.diff(d,axis=0)
    r=lambda th:((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>th)).sum()/len(A)*20
    return dict(rev03=round(r(.3),1),rev1=round(r(1),2),rms_step_change=round(float(np.sqrt((acc**2).mean())),2))
for name,want in (('AUTO ticks',0),('HUMAN ticks',1)):
    acc={}; seam={'rand':[], 'fixed':[]}; spread=[]; w=[]
    for i in (9,10,13,14):
        e=eps[i]
        for a,b in segs(e['human'].astype(int)):
            if e['human'][a]!=want or b-a<24: continue
            o={k:[] for k in('raw','proj','half','raw_fixednoise','mean8')}
            for t in range(a,b-4,4):
                C=q(e,t); F=q(e,t,fixed)[0]; c=C[0]; spread.append(C[:,1:,:5].std(0).mean()); w.append(abs(np.diff(c[1:,:5],2,axis=0)).mean())
                for k,src in (('raw',c),('proj',c),('half',c),('raw_fixednoise',F),('mean8',C.mean(0))):
                    anc=o[k][-1] if o[k] else e['actions'][t]; r=src[1:].copy()
                    if k=='proj': r=anc+P@(r-anc)
                    if k=='half': r[0]=.5*anc+.5*r[0]
                    if o[k] and k in('raw','raw_fixednoise'): seam['rand' if k=='raw' else 'fixed'].append(abs(r[0]-anc)[:5])
                    o[k]+=list(r)
            for k in o: acc.setdefault(k,[]).append((stats(o[k]),len(o[k])))
    print('==',name,'queries',len(spread),'| spread across 8 candidates (deg)',round(float(np.mean(spread)),2),'| within-chunk step change',round(float(np.mean(w)),2))
    for k,v in acc.items(): n=sum(x[1] for x in v); print(k,{m:round(sum(x[0][m]*x[1] for x in v)/n,2) for m in v[0][0]})
    for k,v in seam.items(): print('seam jump per joint median',k,np.median(v,0).round(2))
# logged AUTO cmds: step change at seam vs within, phase-aligned
ph={0:[],1:[],2:[],3:[]}; 
hum=[]
for i,e in eps.items():
    if i<3: continue
    for a,b in segs(e['human'].astype(int)):
        A=e['actions'][a:b,:5]; 
        if e['human'][a]: 
            if b-a>3: hum.append(stats(A)['rms_step_change'])
print('logged HUMAN rms step change',np.median(hum).round(2)); 
L=[stats(eps[i]['actions'][a:b]) for i in range(3,15) for a,b in segs(eps[i]['human'].astype(int)) if not eps[i]['human'][a] and b-a>40]; print('logged AUTO medians',{k:round(float(np.median([x[k] for x in L])),2) for k in L[0]})
