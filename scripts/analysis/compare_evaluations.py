import numpy as np, json, glob, sys
sys.path.insert(0, ".")
from live_imitation.grasp import find_holds
np.set_printoptions(precision=1, suppress=True, linewidth=250)
R="./results/sessions/"
def load(s):
    d=R+s+"/"; tries={t["spot"]:t for t in map(json.loads,open(d+"eval_tries.jsonl"))}
    tab={r["episode_id"]:r for r in map(json.loads,open(d+"table_objects.jsonl"))}
    eps={int(f.split("ep_")[1][:4]):np.load(f) for f in sorted(glob.glob(d+"ep_*.npz"))}
    return tries,tab,eps
def describe(z):
    q=z["states"].astype(float); a=z["actions"].astype(float); n=len(q)
    holds=find_holds(q[:,5],a[:,5],z["loads_pct"][:,5])
    closes=int(((a[1:,5]<20)&(a[:-1,5]>=20)).sum())
    if not holds: stage="never closed" if closes==0 else f"closed on nothing x{closes}"
    else:
        h=holds[-1]; stage={"released":"released","lost":"slipped","held_at_end":"HELD AT END"}[h.ended]
        stage+=f" (held {sum(x.end_s-x.start_s for x in holds):.0f}s, {len(holds)} holds)"
    # still time in last hold
    still=0.0
    if holds and holds[-1].ended=="held_at_end":
        a0=int(holds[-1].start_s*20); mv=np.abs(q[a0+20:,:5]-q[a0:-20,:5]).max(1) if n-a0>25 else np.array([])
        still=float((mv<2).sum()/20)
    return stage, holds, still, q[-1]
C=load(sys.argv[1]); A=load(sys.argv[2]); Aold=load(sys.argv[3])
lay=json.load(open("./config/layouts/cube_2x2.json")); Cn={s["name"]:s["centre_mm"] for s in lay["spots"]}
cnt={"A":{}, "C":{}, "Aold":{}}; dpos=[]; rot=[]
print("spot centre | C: start near-pt, rot, result | A new: start near-pt, rot, result | placement gap mm")
for sp in sorted(A[0], key=lambda n: Cn[n][1]):
    line=f"{sp} {str(Cn[sp]):10s}"; pos={}
    for nm,(tries,tab,eps) in (("C",C),("A",A),("Aold",Aold)):
        t=tries[sp]; z=eps[t["episode_id"]]; o=(tab[t["episode_id"]].get("objects") or [{}])[0]
        stage,holds,still,qend=describe(z); ok=t["success"] or (nm=="Aold" and sp=="T15")
        key="success" if ok else stage.split(" (")[0].split(" x")[0]; cnt[nm][key]=cnt[nm].get(key,0)+1
        if nm!="Aold":
            pos[nm]=np.array(o.get("near_mm",[np.nan,np.nan])); 
            line+=f" | {nm} {pos[nm]} rot {o.get('edge_deg') and round(o['edge_deg']):>4} {'OK ' if ok else 'FAIL'} {t['seconds']:4.1f}s {'' if ok else stage}{f', still {still:.0f}s, end pose {qend[:5]}' if (not ok and still>0) else ''}"
            rot.append((nm,ok,o.get("edge_deg")))
    g=float(np.linalg.norm(pos["A"]-pos["C"])); dpos.append(g); print(line+f" | gap {g:.1f}")
print("\nplacement gap between the two evaluations: median",np.median(dpos).round(1),"max",np.max(dpos).round(1))
for nm in ("Aold","A","C"): print(nm,"outcomes:",cnt[nm])
for nm in ("A","C"):
    ok=[abs(r[2]) for r in rot if r[0]==nm and r[1] and r[2] is not None]; no=[abs(r[2]) for r in rot if r[0]==nm and not r[1] and r[2] is not None]
    print(nm,"median |rotation| successes",np.median(ok).round(1),"failures",np.median(no).round(1) if no else None)
# training: after 'w' how long does the episode run after the last human tick
for nm,s in (("C train",sys.argv[4]),("A train",sys.argv[5])):
    tails=[]; rel_h=[]; carry_pause=[]
    for f in sorted(glob.glob(R+s+"/ep_*.npz")):
        z=np.load(f); h=z["human"].astype(bool); q=z["states"].astype(float); a=z["actions"].astype(float)
        if h.any(): tails.append((len(h)-1-np.flatnonzero(h)[-1])/20)
        for hh in find_holds(q[:,5],a[:,5],z["loads_pct"][:,5]):
            e=min(int(hh.end_s*20),len(h)-1); s0=int(hh.start_s*20)
            if hh.ended=="released" and h[e]:
                # how long the person kept the cube still (arm <2 deg over 0.5 s) before opening
                mv=np.abs(q[s0+10:e,:5]-q[s0:e-10,:5]).max(1) if e-s0>12 else np.array([9.])
                k=0
                for v in mv[::-1]:
                    if v<2: k+=1
                    else: break
                carry_pause.append(k/20); rel_h.append((hh.end_s-hh.start_s))
    print(nm,"| ticks after your last driven tick: median s",np.median(tails),"max",np.max(tails),"| person-driven releases",len(rel_h),"hold length median s",np.median(rel_h).round(1),"| still time just before you opened: median s",np.median(carry_pause).round(2),"p90",np.percentile(carry_pause,90).round(2))
