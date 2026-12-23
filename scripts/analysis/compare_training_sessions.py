import numpy as np, json, glob, sys, os, cv2
sys.path.insert(0, ".")
from live_imitation.grasp import find_holds, grasp_stage
from live_imitation.table_objects import TableFinder, EMPTY_TABLE_PICTURE
np.set_printoptions(precision=1, suppress=True, linewidth=250)
R="./results/sessions/"
finder=TableFinder(); finder.set_reference(cv2.imread(str(EMPTY_TABLE_PICTURE)))
def table(s):
    d=R+s+"/"; tab={r["episode_id"]:r for r in map(json.loads,open(d+"table_objects.jsonl"))}
    lay=json.load(open(d+"layout.json")); 
    return d,tab
def eps(s):
    return {int(f.split("ep_")[1][:4]):np.load(f) for f in sorted(glob.glob(R+s+"/ep_*.npz"))}
def stage_of_tick(holds,n):
    st=np.zeros(n,int)  # 0 before first hold, 1 holding, 2 after a hold ended (not holding)
    seen=False
    for h in holds:
        a,b=int(h.start_s*20),int(h.end_s*20); st[a:b]=1; st[b:]=2
    return st
def runs(mask):
    idx=np.flatnonzero(mask); 
    if not len(idx): return []
    cut=np.flatnonzero(np.diff(idx)>1); starts=np.r_[idx[0],idx[cut+1]]; ends=np.r_[idx[cut],idx[-1]]+1
    return list(zip(starts,ends))
out={}
for name,s in (("C",sys.argv[1]),("A",sys.argv[2])):
    d,tab=table(s); E=eps(s); rows=[]; place=[]
    spots={}
    for ep,z in E.items():
        r=tab.get(ep)
        if r is None or not r.get("objects"):
            p=d+f"table/ep_{ep:04d}_start_raw.png"
            if os.path.exists(p):
                try:
                    rd=finder.find(cv2.imread(p)); o=max(rd.objects,key=lambda o:1) if rd.objects else None
                    near=list(o.near_mm) if o else None; edge=o.edge_deg if o else None
                except Exception as e: near=None; edge=None
            else: near=None; edge=None
            planned=None
        else:
            o=r["objects"][0]; near=o["near_mm"]; edge=o.get("edge_deg"); planned=r.get("planned")
        h=z["human"].astype(bool); q=z["states"].astype(float); a=z["actions"].astype(float); n=len(h)
        holds=find_holds(q[:,5],a[:,5],z["loads_pct"][:,5]); st=stage_of_tick(holds,n)
        hr=runs(h)
        sp=np.abs(np.diff(q[:,:5],axis=0)).max(1)*20  # deg/s worst joint
        row=dict(ep=ep,y=int(z["outcome_y"]),n=n,human_s=h.sum()/20,net=len(z["plan_ticks"])>0,near=near,edge=edge,planned=planned,
                 takeover_at=[int(x[0])/20 for x in hr], takeover_stage=[int(st[x[0]]) for x in hr],
                 handback=[int(x[1])/20 for x in hr if x[1]<n],
                 holds=[(hh.start_s,hh.end_s,hh.width,hh.ended,bool(h[min(int(hh.start_s*20),n-1)]),bool(h[min(int(hh.end_s*20),n-1)])) for hh in holds],
                 h_by_stage=[int((h&(st==k)).sum()) for k in range(3)],
                 hspeed=float(np.median(sp[h[1:]])) if h.sum()>5 else np.nan, hpeak=float(np.percentile(sp[h[1:]],95)) if h.sum()>5 else np.nan,
                 hpause=float((sp[h[1:]]<5).mean()) if h.sum()>5 else np.nan,
                 grip_cmd_min_h=float(a[h,5].min()) if h.any() else np.nan,
                 squeeze=[float(np.median((q[:,5]-a[:,5])[int(hh.start_s*20):int(hh.end_s*20)])) for hh in holds],
                 end_tail=float(n/20-(holds[-1].end_s if holds else 0)))
        rows.append(row)
    out[name]=rows
    demos=[r for r in rows if not r["net"]]; live=[r for r in rows if r["net"]]
    print(f"\n===== {name}  session {s}: {len(rows)} episodes, {len(demos)} demonstrations, {len(live)} live")
    def med(v): v=[x for x in v if x==x]; return round(float(np.median(v)),1) if v else None
    print("DEMOS  human s",med([r["human_s"] for r in demos]),"| start of driving s",med([r["takeover_at"][0] for r in demos]),"| holds per demo",med([len(r["holds"]) for r in demos]),
          "| time driving->first hold s",med([r["holds"][0][0]-r["takeover_at"][0] for r in demos if r["holds"]]),"| hold length s",med([r["holds"][0][1]-r["holds"][0][0] for r in demos if r["holds"]]),
          "| hold width",med([r["holds"][0][2] for r in demos if r["holds"]]),"| squeeze (pos-cmd)",med([r["squeeze"][0] for r in demos if r["holds"]]),"| grip cmd min",med([r["grip_cmd_min_h"] for r in demos]),
          "| after-release tail s",med([r["end_tail"] for r in demos]),"| speed med/p95 deg/s",med([r["hspeed"] for r in demos]),med([r["hpeak"] for r in demos]),"| share of ticks <5deg/s",med([r["hpause"] for r in demos]))
    print("   demo hold endings:",[r["holds"][-1][3] if r["holds"] else "none" for r in demos])
    tk=[r for r in live if r["takeover_at"]]
    stg=[r["takeover_stage"][0] for r in tk]
    print("LIVE   with takeover",len(tk),"| first takeover at s",med([r["takeover_at"][0] for r in tk]),"| takeover stage counts [before any hold, holding, after a hold ended]:",[stg.count(k) for k in range(3)],
          "| episodes with >1 takeover",sum(len(r["takeover_at"])>1 for r in tk),"| handed back to network",sum(len(r["handback"])>0 for r in tk))
    print("   human seconds in live episodes by stage [approach, holding, after]:",np.array([sum(r["h_by_stage"][k] for r in live) for k in range(3)])/20,
          "| in demos:",np.array([sum(r["h_by_stage"][k] for r in demos) for k in range(3)])/20)
    # who grasped / who released
    g_net=g_hum=r_net=r_hum=lost_net=lost_hum=0
    for r in live:
        for (s0,e0,w,end,hs,he) in r["holds"]:
            if hs: g_hum+=1
            else: g_net+=1
            if end=="released": r_hum+=he; r_net+=(not he)
            if end=="lost": lost_hum+=he; lost_net+=(not he)
    print("   grasps started by network",g_net,"by person",g_hum,"| releases by network",r_net,"by person",r_hum,"| slips while network",lost_net,"while person",lost_hum)
    print("   LIVE human: speed med/p95",med([r["hspeed"] for r in tk]),med([r["hpeak"] for r in tk]),"| share <5deg/s",med([r["hpause"] for r in tk]),"| squeeze in person-started holds",med([sq for r in live for sq,hh in zip(r["squeeze"],r["holds"]) if hh[4]]),"| squeeze in network-started holds",med([sq for r in live for sq,hh in zip(r["squeeze"],r["holds"]) if not hh[4]]),"| hold width person/network",med([hh[2] for r in live for hh in r["holds"] if hh[4]]),med([hh[2] for r in live for hh in r["holds"] if not hh[4]]))
    # takeover within hold: how long had the network been holding before takeover
    wait=[]
    for r in tk:
        t0=r["takeover_at"][0]
        for hh in r["holds"]:
            if hh[0]<=t0<hh[1] and not hh[4]: wait.append(t0-hh[0])
    print("   takeovers while the network was holding the cube:",len(wait),"| seconds it had held before you took over (median)",med(wait))
    # placement
    P=[(r["ep"],r["planned"]["name"],np.array(r["near"])-np.array(r["planned"]["centre_mm"]),r["edge"]) for r in rows if r["planned"] and r["near"]]
    off=np.array([p[2] for p in P]); m=np.median(off,0); res=off-m
    print("PLACE  measured episodes",len(P),"of",len(rows),"| usual offset near-point minus planned centre",m,"| scatter around it: median",np.median(np.linalg.norm(res,axis=1)).round(1),"mm, p90",np.percentile(np.linalg.norm(res,axis=1),90).round(1),"max",np.linalg.norm(res,axis=1).max().round(1),
          "| rotation: median |deg|",np.median(np.abs([p[3] for p in P if p[3] is not None])).round(1),"range",np.min([p[3] for p in P if p[3] is not None]).round(0),np.max([p[3] for p in P if p[3] is not None]).round(0))
    ys=np.array([r["near"][1] for r in rows if r["near"] and r["net"]]); print("   live cube near-point y: share with y>=77 (far half)",(ys>=77).mean().round(2),"| n",len(ys),"| unmeasured-live episodes recovered from raw pictures",sum(1 for r in rows if r["planned"] is None and r["near"]))
    out[name+"_place"]={p[1]:(p[2]-m) for p in P}
json.dump({k:[{kk:(vv if not isinstance(vv,np.ndarray) else vv.tolist()) for kk,vv in r.items()} for r in v] for k,v in out.items() if not k.endswith("_place")},open(os.path.dirname(__file__)+"/rows.json","w"),default=str)
# same demo spots: placement difference C vs A
common=sorted(set(out["C_place"])&set(out["A_place"]))
dd=np.array([out["A_place"][k]-out["C_place"][k] for k in common]); print("\nSame planned spot in both sessions:",len(common),"| A minus C placement, median distance",np.median(np.linalg.norm(dd,axis=1)).round(1),"mm, max",np.linalg.norm(dd,axis=1).max().round(1))
