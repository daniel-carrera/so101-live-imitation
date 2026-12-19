import numpy as np,glob
R='./results/sessions/'; np.set_printoptions(precision=2,suppress=True,linewidth=170)
J=['pan','lift','elbow','wflex','wroll']
def segs(h):
    c=np.flatnonzero(np.diff(h))+1; return zip(np.r_[0,c],np.r_[c,len(h)])
for s in ('20261217_214523','20261217_220158'):
    rows=[]
    for f in sorted(glob.glob(R+s+'/ep_*.npz')):
        z=np.load(f); A=z['actions'][:,:5];Q=z['states'][:,:5];h=z['human'].astype(int);L=abs(z['loads_pct'][:,:5]);C=abs(z['currents_ma'][:,:5])
        if int(z['episode_id'])<3: continue
        for a,b in segs(h):
            if b-a<24: continue
            u=b
            if h[a]==0:
                while u>a+1 and np.allclose(A[u-1],A[u-2],atol=1e-3): u-=1
            for t in range(a+2,u-1):
                dq0=Q[t]-Q[t-1];dq1=Q[t+1]-Q[t];da0=A[t]-A[t-1];da1=A[t+1]-A[t]
                rows.append((h[a],Q[t,1],Q[t,2],L[t,1],C[t,1],((dq0*dq1<0)&(np.minimum(abs(dq0),abs(dq1))>.1)).sum(),((da0*da1<0)&(np.minimum(abs(da0),abs(da1))>.3)).sum(),abs(dq1-dq0).max(),abs(da1-da0).max(),abs(A[t]-Q[t]).max(),abs(dq1).max(), *((dq0*dq1<0)&(np.minimum(abs(dq0),abs(dq1))>.1)).astype(int)))
    X=np.array(rows); print('=====',s,'ticks auto/human',(X[:,0]==0).sum(),(X[:,0]==1).sum()); print('lift range',np.percentile(X[:,1],[1,50,99]).round(0),'elbow range',np.percentile(X[:,2],[1,50,99]).round(0),'corr(lift current, lift)',round(float(np.corrcoef(X[:,4],X[:,1])[0,1]),2),'corr(lift current, elbow)',round(float(np.corrcoef(X[:,4],X[:,2])[0,1]),2))
    for key,col in (('lift current mA',4),('elbow angle',2),('lift angle',1)):
        qs=np.percentile(X[:,col],[0,25,50,75,100])
        for w,nm in ((0,'AUTO '),(1,'HUMAN')):
            out=[]
            for i in range(4):
                m=(X[:,0]==w)&(X[:,col]>=qs[i])&(X[:,col]<=qs[i+1])
                if m.sum()<40: out.append('   -  '); continue
                out.append('%4.2f/%4.2f/%4.2f/%4.1f'%(X[m,5].mean()*20,np.percentile(X[m,7],95),np.percentile(X[m,8],95),m.sum()/20))
            print(nm,key,'quartile edges',qs.round(0),'| arm rev/s / arm kink p95 / cmd kink p95 / seconds:',' | '.join(out))
    m=(X[:,0]==0); print('AUTO arm reversals per joint per s',(X[m,11:16].mean(0)*20).round(2),'HUMAN',(X[X[:,0]==1,11:16].mean(0)*20).round(2))
