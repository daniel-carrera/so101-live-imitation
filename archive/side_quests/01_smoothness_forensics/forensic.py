import sys; sys.path.insert(0,'.')
import numpy as np,glob,torch,json
from live_imitation.robot import CHUNK_PROJECTION as P, ChunkExecutor
J=['pan','lift','elbow','wflex','wroll','grip']
S='./results/sessions/20261216_211549/'
eps={int(f.split('ep_')[1][:4]):{k:v for k,v in np.load(f).items()} for f in sorted(glob.glob(S+'ep_*.npz'))}
s=json.load(open(S+'session_summary.json')); print({k:s[k] for k in ('loop_work_ms','inference_ms','policy_lag_ms','grad_steps','final_loss_ema','buffer_frames_D_H')})
print([(e['episode_id'],e['outcome_y'],e['h1_fraction']) for e in s['episodes']])
print('P@1',(P@np.ones(4)).round(3))
def rev(a,th):
    d=np.diff(a,axis=0); return int(((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>th)).sum())
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
for th in (0.1,0.3,1.0):
    tot={0:[0,0],1:[0,0]}; e9={0:[0,0],1:[0,0]}
    for i,e in eps.items():
        if i<3: continue
        for a,b in segs(e['human'].astype(int)):
            r=rev(e['actions'][a:b,:5],th); m=int(e['human'][a]); tot[m][0]+=r; tot[m][1]+=b-a
            if i==9: e9[m][0]+=r; e9[m][1]+=b-a
    print('reversals>',th,'all AUTO/HUMAN per s',[round(tot[m][0]/tot[m][1]*20,2) for m in (0,1)],'ep9',e9)
hb=[];to=[];hbc=[]
for i,e in eps.items():
    h=e['human'].astype(int);a=e['actions'];q=e['states']
    for t in np.flatnonzero(np.diff(h)==-1)+1:
        hb.append(np.abs(a[t]-a[t-1])[:5].max()); hbc.append(abs(a[t]-q[t]).max())
    # takeover: sync start = last run of constant cmd before h=1
    for t in np.flatnonzero(np.diff(h)==1)+1:
        u=t-1
        while u>0 and np.allclose(a[u-1],a[t-1],atol=1e-3) : u-=1
        if i>=3 and u>0: to.append(np.abs(a[u]-a[u-1])[:5].max())
print('handback jumps n',len(hb),'median',np.median(hb).round(2),'max',np.max(hb).round(2),'bootstrap |cmd-q|',np.max(hbc))
print('takeover(sync start) jumps n',len(to),np.median(to).round(2),np.max(to).round(2))
e=eps[9]; print('ep9 955-960 lift q/cmd/h',[(t,round(float(e['states'][t,1]),2),round(float(e['actions'][t,1]),2),int(e['human'][t])) for t in range(954,961)])
print('tracking err human median per joint',np.median(np.concatenate([abs(x['actions']-x['states'])[x['human']==1] for x in eps.values()]),0).round(2))
for i,e in eps.items():
    d=abs(e['actions']-e['states'])
    for j in range(5):
        m=np.r_[0,(d[:,j]>=10).astype(int),0]; st=np.flatnonzero(np.diff(m)==1); en=np.flatnonzero(np.diff(m)==-1)
        for a,b in zip(st,en):
            if b-a>=7: print('err>=10',i,J[j],a,b-1,round((b-a)/20,2),'s h=',e['human'][a:b].mean().round(2),'mean',d[a:b,j].mean().round(1),'q moved',np.ptp(e['states'][a:b,j]).round(1))
# replay policy open-loop on recorded AUTO observations
from live_imitation.model import FrozenDINOv2Small,LivePolicy
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); pol=LivePolicy().to(dev).eval()
pol.load_state_dict(torch.load(S+'policy.pt',map_location=dev,weights_only=True)['model_state_dict'])
torch.manual_seed(0); R={k:[0,0] for k in('raw','proj')}; R['seam']=[0,0]; within={'raw':0,'proj':0,'seam':0}; jump=[];n=0
for i in (9,13):
    e=eps[i];h=e['human'].astype(int)
    for a,b in segs(h):
        if h[a] or b-a<12: continue
        out={k:[] for k in R}; 
        for t in range(a,b-4,4):
            with torch.inference_mode():
                p=enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0)
                c=pol.predict_chunks(p,torch.from_numpy(e['states'][t]).to(dev)[None])[0].cpu().numpy()
            n+=1
            for k in R:
                anc=e['actions'][t] if not out[k] else out[k][-1]
                r=c[1:].copy()
                if k=='proj': r=anc+P@(r-anc)
                if k=='seam': r[0]=.5*anc+.5*r[0]
                if out[k] and k=='raw': jump.append(abs(r[0]-anc)[:5].max())
                within[k]+=rev(r[:,:5],.3)
                out[k]+=list(r)
        for k in R: R[k][0]+=rev(np.array(out[k])[:,:5],.3); R[k][1]+=len(out[k])
print('open loop replay queries',n,'reversals/s >0.3deg',{k:round(v[0]/v[1]*20,2) for k,v in R.items()},'within-chunk count',within,'raw seam jump median/p95',np.percentile(jump,[50,95]).round(2))
