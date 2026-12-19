import sys; sys.path.insert(0,'.'); sys.argv=['x']
import numpy as np,glob,torch
from live_imitation.model import FrozenDINOv2Small,LivePolicy
from live_imitation.robot import ChunkExecutor
src=open('./archive/side_quests/01_smoothness_forensics/resid.py').read().split("for s in ('2026")[0]; exec(src)
S=R+'20261216_223415/'
eps={i:dict(np.load(S+'ep_%04d_y%d.npz'%(i,y))) for i,y in((11,1),(13,1),(14,1),(16,1),(17,1))}
dev=torch.device('mps'); enc=FrozenDINOv2Small(img_size=140).to(dev).eval(); pol=LivePolicy().to(dev).eval()
pol.load_state_dict(torch.load(S+'policy.pt',map_location=dev,weights_only=True)['model_state_dict']); torch.manual_seed(0)
fixed=torch.randn(11,8,30,device=dev)
W=np.array([.6,.3,.1,0])[:,None]
names=['now (best of 8)','mean of 8','mean + ema .5','now + ema .5','fixed noise mean']
out={k:[] for k in names};spread=[];inner=[];n=0
for i,e,a,u in runs(eps,0):
    o={k:[] for k in names}; ex=ChunkExecutor(); ex.reset(e['actions'][a])
    for t in range(a,u-4,4):
        with torch.inference_mode():
            p=enc.encode_views(torch.from_numpy(e['images'][t]).to(dev)).unsqueeze(0); q=torch.from_numpy(e['states'][t]).to(dev)[None]
            C=pol.predict_chunks(p,q).cpu().numpy(); Fx=pol.predict_chunks(p,q,fixed).cpu().numpy()
        n+=1; spread.append(C[:,1:,:5].std(0).max())
        r=ex.select_and_load(C,ex.last_cmd)
        for x in r: ex.record_commanded(x); o['now (best of 8)'].append(x)
        for k,c in(('mean of 8',C.mean(0)),('fixed noise mean',Fx.mean(0))):
            anc=o[k][-1] if o[k] else e['actions'][t]; o[k]+=list(c[1:]+W*(anc-c[0]))
    for k in('now (best of 8)','mean of 8','fixed noise mean'): out[k].append(np.array(o[k])[:,:5])
def ema(A,al):
    o=[A[0].copy()]
    for x in A[1:]: o.append(o[-1]+al*(x-o[-1]))
    return np.array(o)
out['mean + ema .5']=[ema(z,.5) for z in out['mean of 8']]; out['now + ema .5']=[ema(z,.5) for z in out['now (best of 8)']]
print('queries',n,'largest joint spread across candidates: median/p95/max deg',np.percentile(spread,[50,95,100]).round(2))
for k in names:
    Z=out[k];N=sum(map(len,Z)); print(k,'rev/s >.1,.3,1',[round(float(sum(rev(z,t).sum() for z in Z)/N*20),1) for t in(.1,.3,1)],'wobble',round(float(np.sqrt((np.concatenate([hf(z) for z in Z])**2).mean())),2))
L=[e['actions'][a:u,:5] for i,e,a,u in runs(eps,0)];N=sum(map(len,L)); print('live log same eps',[round(float(sum(rev(z,t).sum() for z in L)/N*20),1) for t in(.1,.3,1)])
