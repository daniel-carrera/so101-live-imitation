import numpy as np,glob,json
R='./results/sessions/'; np.set_printoptions(precision=2,suppress=True,linewidth=170)
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return list(zip(np.r_[0,c],np.r_[c,len(h)]))
for s,nm in (('20261217_221423','curve + seam decay'),('20261217_214523','curve'),('20261217_220158','curve + last command')):
    T=[];still=[];spd=[];first=[];runlen=[];hf=[];ntk=[];stillrun=[];path=[]
    for f in sorted(glob.glob(R+s+'/ep_*.npz')):
        z=np.load(f); i=int(z['episode_id'])
        if i<3: continue
        A=z['actions'][:,:5];Q=z['states'][:,:5];h=z['human'].astype(int); sg=segs(h)
        tk=sum(1 for a,b in sg if h[a]==1); ntk.append(tk); hf.append(h.mean()); T.append(len(h))
        fh=np.flatnonzero(h); first.append((fh[0] if len(fh) else len(h))/20)
        for a,b in sg:
            if h[a]: continue
            u=b
            while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
            if u-a<20: continue
            runlen.append((u-a)/20); v=np.abs(np.diff(Q[a:u],axis=0)).max(1)  # deg per tick, fastest joint
            spd+=list(v); w=np.convolve((v<0.15).astype(float),np.ones(20),'valid')==20; still.append((w.sum(),len(v)))
            path.append((np.abs(np.diff(Q[a:u],axis=0)).sum(), np.abs(Q[u-1]-Q[a]).sum()))
    st=np.array(still); p=np.array(path)
    print('%-28s eps %2d | length s median %4.1f | takeovers/ep %.1f | human share %.2f | s before first takeover median %4.1f | network run length s median %4.1f | fastest-joint speed deg/s median %4.1f p90 %4.1f | share of network time at a standstill (1 s windows) %.2f | directness %.2f'%(nm,len(T),np.median(T)/20,np.mean(ntk),np.mean(hf),np.median(first),np.median(runlen),np.median(spd)*20,np.percentile(spd,90)*20,st[:,0].sum()/st[:,1].sum(),p[:,1].sum()/p[:,0].sum()))
