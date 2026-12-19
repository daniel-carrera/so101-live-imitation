import numpy as np,glob,json
src=open('./archive/side_quests/02_curve_output/resid.py').read().split("for s in ('2026")[0]; exec(src)
for s in ('20261216_215617','20261216_225010','20261217_200454'):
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

print('===== seam phase, AUTO only: command reversals >0.3 deg by tick%4 since plan start, and |step change| at seam')
for s in ('20261216_215617','20261216_223415','20261217_200454'):
    eps=load(s); jumps=[]; 
    for i,e in eps.items():
        A=e['actions'][:,:5]; h=e['human'].astype(int)
        d=np.diff(A,axis=0)
        for t in range(2,len(A)):
            if h[t]==0 and h[t-1]==0 and h[t-2]==0:
                jumps.append(np.abs(d[t-1]-d[t-2]).max())
    j=np.array(jumps); print(s,'n',len(j),'|accel-of-command| median/p90/p99 deg',np.percentile(j,[50,90,99]).round(2))
