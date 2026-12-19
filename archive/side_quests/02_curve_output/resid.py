import numpy as np,glob,json
R='./results/sessions/'
J=['pan','lift','elbow','wflex','wroll']
def load(s): return {int(f.split('ep_')[1][:4]):{k:v for k,v in np.load(f).items() if k!='images'} for f in sorted(glob.glob(R+s+'/ep_*.npz'))}
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
def runs(eps,want):
    for i,e in eps.items():
        if i<3: continue
        for a,b in segs(e['human'].astype(int)):
            if e['human'][a]!=want: continue
            A=e['actions'];u=b
            if not want:
                while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
            if u-a>=24: yield i,e,a,u
def rev(A,th):
    d=np.diff(A,axis=0); return ((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>th))
def hf(A):  # rms after removing a 0.45 s centred moving average
    k=np.ones(9)/9; return np.stack([A[4:-4,j]-np.convolve(A[:,j],k,'valid') for j in range(A.shape[1])],1)
for s in ('20261216_215617','20261216_221252','20261216_223415'):
    eps=load(s); sm=json.load(open(R+s+'/session_summary.json'))
    if s.endswith('223415'): print([(x['episode_id'],x['outcome_y'],x['steps'],x['h1_steps']) for x in sm['episodes']],sm['loop_work_ms'],sm['inference_ms'])
    print('=====',s)
    for nm,w in (('AUTO',0),('HUMAN',1)):
        rs=list(runs(eps,w)); N=sum(u-a for *_,a,u in rs)
        for src in('actions','states'):
            Z=[e[src][a:u,:5] for _,e,a,u in rs]
            h=np.concatenate([hf(z) for z in Z]); st=np.concatenate([abs(np.diff(z,axis=0)) for z in Z])
            print(nm,src,'rev/s >.1,.3,1:',[round(sum(rev(z,t).sum() for z in Z)/N*20,2) for t in(.1,.3,1)],'wobble rms/joint',np.sqrt((h**2).mean(0)).round(2),'median step',np.median(st,0).round(2))
eps=load('20261216_223415')
ph=np.zeros(4);W=[[],[],[],[]]
for i,e,a,u in runs(eps,0):
    A=e['actions'][a:u,:5]; r=rev(A,.1)
    for k in range(len(r)): ph[(k+1)%4]+=r[k].sum()
    d=np.diff(A,axis=0); 
    for k in range(len(d)): W[k%4]+=list(abs(d[k]))
print('reversal share by phase',(ph/ph.sum()).round(2),'median step',[round(float(np.median(w)),2) for w in W])
# is the small step wiggle or just slow motion? directness = |net move over 1 s| / path length
for nm,w in(('AUTO',0),('HUMAN',1)):
    n=[];still=[]
    for i,e,a,u in runs(eps,w):
        A=e['actions'][a:u,:5]
        for t in range(0,len(A)-20,10):
            p=abs(np.diff(A[t:t+21],axis=0)).sum(0); x=abs(A[t+20]-A[t]); 
            for j in range(5):
                if p[j]>1: n.append(x[j]/p[j])
                if x[j]<1: still.append(p[j])
    print(nm,'directness median',round(float(np.median(n)),2),'path travelled in 1 s when going nowhere (deg): median',round(float(np.median(still)),2),'p90',round(float(np.percentile(still,90)),2))
# spectrum
def spec(src,w):
    P=0;c=0
    for i,e,a,u in runs(eps,w):
        A=e[src][a:u,:5]
        for t in range(0,len(A)-40+1,20):
            x=A[t:t+40]; x=x-np.linspace(x[0],x[-1],40); P=P+(abs(np.fft.rfft(x*np.hanning(40)[:,None],axis=0))**2).mean(1);c+=1
    return P/c
f=np.fft.rfftfreq(40,.05)
for src in('actions','states'):
    a,h=spec(src,0),spec(src,1); print(src,'AUTO band share 1-2,2-4,4-6,6-10Hz',[round(float(a[(f>=l)&(f<hh)].sum()/a[f>=1].sum()),2) for l,hh in((1,2),(2,4),(4,6),(6,10.1))],'AUTO/HUMAN power ratio',[round(float(a[(f>=l)&(f<hh)].sum()/h[(f>=l)&(f<hh)].sum()),1) for l,hh in((1,2),(2,4),(4,6),(6,10.1))])
# post filters on logged AUTO commands (open loop)
def dead(A,th):
    o=[A[0].copy()]
    for x in A[1:]:
        y=o[-1].copy(); m=abs(x-y)>th; y[m]=x[m]; o.append(y)
    return np.array(o)
def ema(A,al):
    o=[A[0].copy()]
    for x in A[1:]: o.append(o[-1]+al*(x-o[-1]))
    return np.array(o)
def lead(A,al):  # double-ema without steady ramp lag
    o=ema(A,al); return 2*o-ema(o,al)
F={'none':lambda A:A,'deadband .5':lambda A:dead(A,.5),'ema .5':lambda A:ema(A,.5),'ema .3':lambda A:ema(A,.3)}
for k,g in F.items():
    Z=[(e['actions'][a:u,:5],g(e['actions'][a:u,:5])) for _,e,a,u in runs(eps,0)]; N=sum(len(z[0]) for z in Z)
    h=np.concatenate([hf(z[1]) for z in Z])
    print('filter',k,'rev/s >.1,.3',[round(sum(rev(z[1],t).sum() for z in Z)/N*20,2) for t in(.1,.3)],'wobble rms',round(float(np.sqrt((h**2).mean())),2),'added error mean/p95',[round(float(x),2) for x in(np.mean(np.concatenate([abs(z[0]-z[1]) for z in Z])),np.percentile(np.concatenate([abs(z[0]-z[1]) for z in Z]),95))])
