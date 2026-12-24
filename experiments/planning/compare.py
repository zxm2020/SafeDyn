"""All arms retain the SafeDyn final guard, including its ordinary recovery.
Additional search/rejection feedback are upstream of the unmodified guard.
"""
from experiments.shared import *
from experiments.navigation import episodes as X
SCENES=['dense','narrow','blocked']
EXTRA=['tight','overlap','periodic','uncertain','leaving','window']
ARMS=['StandardPlanner','Fixed','Tuned','Split','Recovery','Feedback','FixedFull','Full']
BASE=(1.,50,10,6,3)
def scene(name,s,low):
    if name in SCENES:return E.world(name,s,low=low)
    rng=np.random.default_rng(s);t=np.arange(1041)*.05
    if name=='overlap':return E.world('dense',s,n=5+s%5)
    if name=='uncertain':return E.world('dense',s,n=3)
    y=rng.uniform(.52,.94);x=rng.uniform(1.6,2.9)
    phase=rng.uniform(0,1.5)
    if name=='tight':ys=[(y+.55*np.clip((t-4)/4,0,1))*sign for sign in (1,-1)]
    if name=='periodic':ys=[1.25*np.sin((.7+.09*(s%4))*t+phase)]
    if name=='leaving':ys=[np.clip(t-1.1-phase,0,5)*rng.uniform(.35,.85)]
    if name=='window':
        period=rng.uniform(4.,7.)
        ys=[1.5*np.maximum(0,np.sin(t*2*np.pi/period+phase))**2]
    return np.stack([np.stack([np.full_like(t,x),a],axis=1) for a in ys]),np.full(len(ys),.24)
def bank(p,goal,intent,c,r,planning,tr,vis,rng,side,profile,arm,failed,stuck):
    alpha,N,H,hold,trigger=profile
    coupled=arm in ['Fixed','Tuned','FixedFull']
    recovery=arm in ['Recovery','Full','FixedFull']
    feedback=arm in ['Feedback','Full','FixedFull']
    radius=r if coupled else planning
    if arm=='StandardPlanner':
        a=D.choose_weighted(p,goal,intent,c,planning,rng,side,1.)
        return a,planning,0,0
    if arm=='Full':
        # Less speculative horizon under heavy uncertainty. Never affects certification.
        radius=np.minimum(r,radius+np.clip(r-radius,0,.35)*.25*np.linspace(0.,1.,21))
    dt=np.arange(1,H+1)*.1
    pts=tr[:,None,:2]+dt[:,None]*tr[:,None,2:]
    radii=radius[:,np.minimum(20,np.arange(1,H+1)*2)]
    if H>10:radii[:,10:]+=.1*(dt[10:]-1)
    u=rng.normal([intent.v,intent.omega],[.18,.34],(N,H,2))
    j=N//5
    u[:j,:,1]+=.75*side;u[j:2*j,:,1]-=.75*side
    u[2*j:3*j,:max(H//3,1),0]*=.1
    if recovery and stuck>=trigger:
        u[3*j:4*j,:H//2,1]=1.2
        u[4*j:,:H//2,1]=-1.2
        u[3*j:,:H//2,0]*=.1
    if feedback and failed in ('Z','R','B','V','lookahead'):
        u[:N//2,:3,0]*=.45
        if failed=='V':u[:,:2,0]=np.minimum(u[:,:2,0],G.cap(vis))
    u=np.clip(u,[0,-1.2],[.8,1.2])
    xy=D.path(p,u,.1)
    gap=(norm(xy[:,None]-pts[None])-.25-radii[None]).min(1)
    cost=norm(xy[:,-1]-goal)**2
    cost+=(.50 if arm=='Tuned' else 1.)*(6*np.maximum(.20-gap,0)**2+.15*np.exp(-4*np.maximum(0,gap))).sum(1)
    cost+=.05*(np.diff(u,axis=1)**2).sum((1,2))+.03*(u[:,:,0]<.05).sum(1)
    if recovery:cost+=.2*np.maximum(0,-side*u[:,:,1]).sum(1)
    idx=np.argsort(cost)[:5]
    a=np.average(u[:,0],weights=np.exp(cost.min()-cost),axis=0)
    candidates=[a,*u[idx,0]]
    # Common conservative screening of a fixed number of proposals. No truth access.
    valid=[]
    for q in candidates:
        if q[0]>.03 and G.predicates(p,q,tr,c,r,vis)=='pass':valid.append(q)
    if feedback and failed!='pass' and valid:a=valid[0]
    return a,radius,len(valid),len(candidates)
def opportunity(p,goal,vis,true):
    # Independent finite library. Require forward progress, visible braking space, and true swept clearance.
    acts=np.array([(v,w) for v in (.1,.25,.45,.65) for w in (-1.2,-.6,0.,.6,1.2)])
    xy=D.path(p,np.repeat(acts[:,None,:],15,axis=1),.1)
    ok=(norm(xy[:,4]-goal)+.02<norm(p.position-goal))&(brake(acts[:,0])<=vis)
    if not ok.any():return 0
    pos=np.concatenate([np.broadcast_to(p.position,(int(ok.sum()),1,2)),xy[ok]],axis=1)
    rel=pos[:,None]-true[None,:,::2];z=rel[:,:,:-1];d=np.diff(rel,axis=2)
    f=np.clip(-np.sum(z*d,3)/np.maximum(1e-15,np.sum(d*d,3)),0,1)
    return int((norm(z+f[:,:,:,None]*d).min((1,2))>.4913).any())
def one(job):
    split,s,name,idx,arm,profile=job
    cal=split=='cal'
    rt=E.routes['cal' if cal else 'eval'][idx]
    env=X.Env(rt)
    true,rad=scene(name,s,split=='low')
    tracker=E.Tracker(true,s)
    p=RobotState(0.,0.,0.);pilot=G.Pilot()
    policy=E.GoalFollowingVLNPolicy(.8,1.2);rng=np.random.default_rng(s)
    side=1 if s%2 else -1
    rows=[];pr=[0.];points=[p.position];prev='pass';holds=0
    for i in range(500):
        t0=T();goal=env.target(p)
        tr,cov=tracker.step(true,i,'base')
        conf=np.full(len(tr),.35 if name=='uncertain' else 1.)
        tr,c,r,plan=G.predict(tr,cov,rad,conf,1.35,i,'base',tracker.missed)
        if arm!='StandardPlanner':
            plan=rad[:,None]+.05+profile[0]*(plan-rad[:,None]-.05)
            plan=np.minimum(plan,r)
        vis=env.visible(p)
        intent=policy.propose(p,goal)
        if not cal and i<5:intent=type(intent)(*X.policy_start(idx,rt,env.rot+p.theta))
        if arm in ('Full','Recovery','FixedFull') and pilot.stuck>=profile[4] and pilot.stuck%profile[3]==0:side=-side
        nom,planning,nvalid,ncheck=bank(p,goal,intent,c,r,plan,tr,vis,rng,side,profile,arm,prev,pilot.stuck)
        a,prev,path,_=pilot.commit(p,goal,nom,tr,c,r,vis,i,t0,env,planning)
        ms=(T()-t0)/1e6
        if pilot.timer and pilot.side:side=pilot.side
        pilot.stuck=pilot.stuck+1 if abs(a[0])<.03 else 0
        holds=holds+1 if path=='no_write' else 0
        alt=opportunity(p,goal,vis,true[:,2*i:2*i+31])
        view=env.visible(RobotState(p.x,p.y,p.theta+math.pi)) if a[0]<0 else vis
        boundary=any(not E.independent(p,b,true[:,2*i:2*i+31],vis) for b in [(.1,.6),(.1,-.6),(.16,0.)]) if i==499 else False
        p=env.advance(p,a)
        points.append(p.position)
        pr.append(float(np.clip(1-env.distance/max(env.start,1e-6),0,1)))
        rows.append([*a,prev,path,ms,alt,view,nvalid,ncheck,*p.position,pr[-1]])
        if env.distance<=.30 or norm(p.position-true[:,2*i+2]).min()<=.30 or holds>=3:break
    a=np.array([r[:2] for r in rows]);m=len(rows)
    flags,dist=E.oracle_series(points,a,true,[r[6] for r in rows])
    def slow(k):
        return int(m>=k and np.any((np.convolve((np.abs(a[:,0])<.03).astype(int),np.ones(k),'valid')==k)&(np.subtract(pr[k:],pr[:-k])<.01)))
    fail=0;active=None;times=[]
    for j,row in enumerate(rows):
        if row[2]!='pass' and active is None:active=j;fail+=1
        if active is not None and j>active and row[3]=='FullCert' and row[0]>.03 and not flags[j] and pr[j+1]>pr[j]:
            times.append(j-active);active=None
    motion=(abs(a)>.001).any(1)
    auth=np.array([r[3] in ['FullCert','EmergencyCert'] for r in rows])
    opp=np.array([r[5] for r in rows],bool)
    ms=np.array([r[4] for r in rows])
    if not cal:
        tag=f'{split}_{s}_{name}_{arm}_{idx}'
        with gzip.open(O/'steps'/(tag+'.csv.gz'),'wt',newline='',compresslevel=2) as f:
            w=csv.writer(f);w.writerow('v omega primary path elapsed opportunity vis valid checked x y progress unsafe distance'.split())
            w.writerows([row+[int(flag),d] for row,flag,d in zip(rows,flags,dist)])
    return [[split,s,name,idx,arm,*profile,m,pr[-1],slow(30),int(slow(100) or (m==500 and boundary and env.distance>.30)),int(dist.min()<=.30),int(env.distance<=.30),int((motion&~auth).sum()),int((~auth).sum()),int(flags.sum()),int((flags&auth).sum()),fail,len(times),sum(times),int(opp.sum()),int((opp&(abs(a[:,0])<.03)).sum()),int((opp&(a[:,0]>.03)&(~flags)&(np.diff(pr)>0)).sum()),sum(r[7]>0 for r in rows),sum(r[7] for r in rows),sum(r[8] for r in rows),ms.sum(),float(np.quantile(ms,.99)),int((ms>100).sum())]]
HEAD='split seed scene idx method alpha samples horizon hold trigger steps progress freeze timeout contact reached uexec unwritten unsafe fcs rejected restored restore_ticks opportunities stops used discovered valid checked elapsed p99 late'
if __name__=='__main__':
    import pandas as pd
    (O/'steps').mkdir(exist_ok=True)
    profiles={BASE}
    for i,vals in enumerate([[.6,.8,1.,1.2,1.35],[50,100,200],[10,15,20],[5,6,10,15,20],[3,5,10,15]]):
        for v in vals:
            b=list(BASE);b[i]=v;profiles.add(tuple(b))
    jobs=[('cal',s,sc,(i*3+j)%15,'Full',p) for i,s in enumerate(range(51001,51021)) for j,sc in enumerate(SCENES) for p in sorted(profiles)]
    dispatch('calibration',HEAD,jobs,one,18)
    frame=pd.read_csv(O/'calibration.csv.gz')
    group=['alpha','samples','horizon','hold','trigger']
    ranking=frame.groupby(group).agg({'contact':'sum','uexec':'sum','timeout':'sum','freeze':'sum','progress':'mean','elapsed':'sum'}).reset_index().sort_values(['contact','uexec','timeout','freeze','progress','elapsed'],ascending=[True,True,True,True,False,True])
    ranking.to_csv(O/'ranking.csv',index=False)
    p=ranking.iloc[0];config=(float(p.alpha),int(p.samples),int(p.horizon),int(p.hold),int(p.trigger))
    write_json(O/'chosen.json',dict(zip(group,config)))
    print('locked planning settings',config,flush=True)
    for split,ids,scenes in [('pressure',seeds,SCENES),('low',seeds,SCENES),('fresh',FRESH,SCENES),('challenge',FRESH,EXTRA)]:
        jobs=[(split,s,sc,(i*len(scenes)+j+(70 if split=='fresh' else 0))%160,arm,BASE if arm=='StandardPlanner' else config) for i,s in enumerate(ids) for j,sc in enumerate(scenes) for arm in ARMS]
        dispatch('plan_'+split,HEAD,jobs,one,18)
    print('planning_complete')
