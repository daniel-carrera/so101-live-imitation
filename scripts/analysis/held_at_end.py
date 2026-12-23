import numpy as np, json, glob, sys
sys.path.insert(0, ".")
from live_imitation.grasp import find_holds
np.set_printoptions(precision=1, suppress=True, linewidth=250)
R="./results/sessions/"
def train(s):
    rel=[]; holdpose=[]; frozen=[]
    for f in sorted(glob.glob(R+s+"/ep_*.npz")):
        z=np.load(f); h=z["human"].astype(bool); q=z["states"].astype(float); a=z["actions"].astype(float); ep=int(z["episode_id"])
        for hh in find_holds(q[:,5],a[:,5],z["loads_pct"][:,5]):
            s0,e=int(hh.start_s*20),min(int(hh.end_s*20),len(h)-1)
            if hh.ended=="released": rel.append((ep,bool(h[e]),q[e,:5]))
            holdpose.append(q[s0:e][h[s0:e]][:, :5])
            # network holding then person takes over: pose at takeover
            if not h[s0] and h[s0:e].any():
                t=s0+int(np.argmax(h[s0:e])); frozen.append((ep,(t-s0)/20,q[t,:5]))
    return rel, np.concatenate([p for p in holdpose if len(p)]), frozen
relA,holdA,frozA=train(sys.argv[1]); relC,holdC,frozC=train(sys.argv[2])
for nm,rel in (("A",relA),("C",relC)):
    P=np.array([r[2] for r in rel if r[1]]); N=np.array([r[2] for r in rel if not r[1]])
    print(nm,"release pose, person-driven: median",np.median(P,0),"spread (p10..p90)",np.percentile(P,10,0),np.percentile(P,90,0))
    if len(N): print(nm,"release pose, network-driven: median",np.median(N,0))
print("A training: takeovers while the network held the cube (episode, seconds held, pose):")
for ep,t,p in frozA: print("  ",ep,round(t,1),p)
print("C same:",[(ep,round(t,1),p.round(0).tolist()) for ep,t,p in frozC])
E_=R+sys.argv[3]+"/"; tries={t["spot"]:t for t in map(json.loads,open(E_+"eval_tries.jsonl"))}
relP=np.array([r[2] for r in relA if r[1]])
for sp in ("T15","T02","T12","T04"):
    z=np.load(glob.glob(E_+f"ep_{tries[sp]['episode_id']:04d}*.npz")[0]); q=z["states"].astype(float); a=z["actions"].astype(float); tg=z["targets"].astype(float)
    hh=find_holds(q[:,5],a[:,5],z["loads_pct"][:,5])[-1]; s0=int(hh.start_s*20)
    end=q[-1,:5]; d_hold=np.abs(holdA-end).max(1).min(); d_rel=np.abs(relP-end).max(1).min()
    pc=z["plan_chunks"]; pt=z["plan_ticks"]; last=pc[pt>len(q)-100]  # last 5 s of plans
    travel=np.abs(last[:,:,-1,:5]-last[:,:,0,:5]).max(-1)   # per plan per candidate
    gripplan=last[:,:,:,5]
    print(sp,"grasp at",hh.start_s,"s | end pose",end,"| nearest person-driven holding pose in A's training: worst joint",d_hold.round(1),"deg | nearest person release pose",d_rel.round(1),"deg | last 5 s: plan travel median",np.median(travel).round(1),"max",travel.max().round(1),"deg; planned gripper min/median/max",gripplan.min().round(0),np.median(gripplan).round(0),gripplan.max().round(0),"| pose 5 s into hold",q[min(s0+100,len(q)-1),:5])
