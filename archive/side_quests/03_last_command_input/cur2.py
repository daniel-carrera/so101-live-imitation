import sys
import numpy as np,glob,json
src=open('./archive/side_quests/03_last_command_input/resid.py').read().split("for s in ('2026")[0]; exec(src)
for s in ('20261217_214523','20261217_220158'):
    eps=load(s); sm=json.load(open(R+s+'/session_summary.json'))
    print('=====',s,{k:sm.get(k) for k in('grad_steps','final_loss_ema','buffer_frames_D_H','success_episodes','trainer_error','non_finite_skips','archiver_errors','max_step_cmd_deg')},sm['loop_work_ms'],sm['inference_ms'])
    print([(x['episode_id'],x['outcome_y'],x['steps'],round(x['h1_fraction'],2)) for x in sm['episodes']])
    for nm,w in (('AUTO',0),('HUMAN',1)):
        rs=list(runs(eps,w)); N=sum(u-a for *_,a,u in rs)
        for srcn in('actions','states'):
            Z=[e[srcn][a:u,:5] for _,e,a,u in rs]; h=np.concatenate([hf(z) for z in Z])
            print(nm,srcn,'rev/s >.1,.3,1:',[round(float(sum(rev(z,t).sum() for z in Z)/N*20),2) for t in(.1,.3,1)],'wobble rms',round(float(np.sqrt((h**2).mean())),2))
        gap=np.concatenate([abs(e['actions'][a:u,:5]-e['states'][a:u,:5]) for _,e,a,u in rs]); print(nm,'cmd-pos gap median/p95 per joint',np.median(gap,0).round(1),np.percentile(gap,95,axis=0).round(1))
    hb=[];to=[]
    for i,e in eps.items():
        h=e['human'].astype(int);A=e['actions']
        for t in np.flatnonzero(np.diff(h)==-1)+1: hb.append(abs(A[t]-A[t-1])[:5].max())
        for t in np.flatnonzero(np.diff(h)==1)+1:
            u=t-1
            while u>0 and np.allclose(A[u-1],A[t-1],atol=1e-3): u-=1
            if u>0 and i>=3: to.append(abs(A[u]-A[u-1])[:5].max())
    print('handback jump median/max',np.round([np.median(hb),np.max(hb)],2),'n',len(hb),'| takeover jump',np.round([np.median(to),np.max(to)],2),'n',len(to))
    if 'loads_pct' in next(iter(eps.values())):
        L=np.concatenate([abs(e['loads_pct']) for e in eps.values()]);C=np.concatenate([abs(e['currents_ma']) for e in eps.values()]); print('load % p99/max per joint',np.percentile(L,99,axis=0).round(0),L.max(0).round(0),'current mA max',C.max(0).round(0))
    ts=np.concatenate([np.diff(e['timestamps']) for e in eps.values()]); print('tick gaps ms p50/p99/max',np.percentile(ts*1000,[50,99,100]).round(1))
    q=np.concatenate([e['states'][e['human']==1] for i,e in eps.items()]); q2=np.concatenate([e['states'][e['human']==1] for i,e in eps.items() if i<=2 and e['outcome_y']==1] or [q[:1]])
    st=json.load(open(R+s+'/stats.json')); zs=(q-np.array(st['q_mean']))/np.array(st['q_std']); print('q_std',np.round(st['q_std'],1),'a_std',np.round(st['a_std'],1),'max |normalized position| per joint',abs(zs).max(0).round(1))

SS=sys.argv[1] if len(sys.argv)>1 else '20261217_220158'; print('===== plan logs, session',SS)
s=SS; np.set_printoptions(precision=2,suppress=True,linewidth=170)
G=[];Lg=[];mv=[];turn=[];sp=[];ph=np.zeros(4);cl=[];n8=[]
for f in sorted(glob.glob(R+s+'/ep_*.npz')):
    z=np.load(f); 
    if 'plan_ticks' not in z.files: print('no plan log in',f); continue
    A=z['actions'];Q=z['states'];pt=z['plan_ticks'];pc=z['plan_chunks'];ch=z['plan_choice']; h=z['human']
    for i,t in enumerate(pt):
        p=pc[i,ch[i]]; n8.append(ch[i])
        d=np.diff(p[:,:5],axis=0); turn.append(((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>.1)).sum()); sp.append(pc[i,:,:,:5].std(0).mean())
        if t+4<len(A) and (h[t:t+5]==0).all(): cl.append(abs(A[t+1:t+5,:5]-p[1:,:5]).max())
        if i>0 and pt[i-1]==t-4:
            G.append((p[0]-A[t])[:5]); Lg.append((Q[t]-A[t])[:5]); mv.append((A[t]-A[t-3])[:5])
    # reversal phase relative to plan ticks
    d=np.diff(A[:,:5],axis=0)
    for i,t in enumerate(pt):
        for k in range(1,5):
            u=t+k  # command at tick u; reversal centred at u means steps (u-1->u) and (u->u+1)
            if u+1<len(A) and (h[u-1:u+2]==0).all(): ph[k-1]+=((d[u]*d[u-1]<0)&(np.minimum(abs(d[u]),abs(d[u-1]))>.3)).sum()
G,Lg,mv=map(np.array,(G,Lg,mv)); print('plans',len(turn),'handoffs',len(G),'chosen candidate hist',np.bincount(n8,minlength=8))
print('direction changes >0.1 inside chosen plan, mean',round(float(np.mean(turn)),3),'| candidate spread deg',round(float(np.mean(sp)),2),'| max |sent - plan slots1-4| median/p99',np.percentile(cl,[50,99]).round(3))
print('|new slot0 - last cmd| median',np.median(abs(G),0),'p90',np.percentile(abs(G),90,axis=0)); print('|arm - last cmd| median',np.median(abs(Lg),0))
mo=abs(mv)>1; print('moving: share slot0 behind',[round(float(((G[:,j]*np.sign(mv[:,j]))[mo[:,j]]<0).mean()),2) for j in range(5)],'median signed',[round(float(np.median((G[:,j]*np.sign(mv[:,j]))[mo[:,j]])),2) for j in range(5)],'slope vs arm lag',[round(float(np.polyfit(Lg[:,j],G[:,j],1)[0]),2) for j in range(5)])
print('command reversals >0.3 by position after plan tick (t+1 = first command of new plan, t+4 = last):',ph.astype(int),(ph/ph.sum()).round(2))
