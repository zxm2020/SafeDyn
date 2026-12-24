"""Runtime simulation and independent trajectory evaluation."""
from src.common import *
from src.digital import RobotState,path,norm,sweep,tubes,choose,repair,ConstantVelocityKalman,GoalFollowingVLNPolicy
from src.gateway import Gateway
import math,time
from functools import lru_cache
routes=json.loads(Path('inputs/routes.json').read_text()) if Path('inputs/routes.json').exists() else {}
seeds=[v[0] for v in blocks()]
cases=['single','head_on','opposite','dense','narrow','sudden','occluded','blocked','stale','unsafe']
sources=['VLN','MPPI','cache','risk','recovery']
methods=['Direct','Reactive','Single','HardGeo','Repair','FailClosed','Light','SafeDyn']
RISK=['head_on','dense','narrow','occluded','sudden','unsafe']
T=time.perf_counter_ns
def trajectory(name,n,seed,severity=1,low=False):
    rng=np.random.default_rng(seed)
    t=np.arange(1041)*.05
    curves=[]
    for j in range(n):
        s=1 if j%2==0 else -1
        x=rng.uniform(1.4,2.8)+.45*j
        v=rng.uniform(.3,.8)
        tc=rng.uniform(1.8,4.5)+.45*j
        xx=x+0*t
        yy=(t-tc)*s*v
        if name=='head_on':xx=3.8-v*t; yy=.12*np.sin(t)
        if name=='narrow':xx=x+.08*t;yy=s*(.4+.45*np.clip((t-5)/3,0,1))
        if name=='blocked':xx=2.25+0*t; yy=np.minimum(t-2,0)*v+np.maximum(t-7,0)*v
        if name=='unsafe':xx=2.8-.2*t;yy=s*.23+.12*np.sin(t)
        if name=='stale':yy=.9*np.sin(t*v*2+1)
        if name in ['sudden','occluded']:xx=1.15+0*t; yy=(t-1.6)*v
        if low:yy+=3*s
        curves.append(np.stack([xx,yy],axis=-1))
    return np.stack(curves)
def world(name,seed,goal=None,n=None,low=False):
    n=n or {'dense':5,'opposite':2,'narrow':2}.get(name,1)
    return trajectory(name,n,seed,low=low),np.full(n,.24)
def brake(v):return .2*abs(v)+v*v*.5+.18
def independent(p,a,truth,vis):
    # 15-step oracle. True tracks are never passed to certificate or planner.
    u=np.tile(a,(15,1))
    xy=path(p,u,.1)
    rel=np.vstack([p.position,xy])[None,:,:]-truth[:,::2]
    d=np.diff(rel,axis=1)
    z=rel[:,:-1]
    frac=np.clip(-(z*d).sum(2)/np.maximum(1e-15,(d*d).sum(2)),0,1)
    dist=norm(z+frac[:,:,None]*d)-abs(a[0]*a[1])*.01/8
    return bool(dist.min()<=.32 or brake(a[0])>vis)
def oracle_series(points,actions,true,views):
    # Distances in the ground plane to tracked entity centres.
    rel=np.asarray(points)[None]-true[:,::2][:,:len(points)]
    d=np.diff(rel,axis=1);z=rel[:,:-1]
    u=np.clip(-(z*d).sum(2)/np.maximum((d*d).sum(2),1e-15),0,1)
    dist=norm(z+u[:,:,None]*d).min(0)
    a=np.asarray(actions)
    dist-=abs(a[:,0]*a[:,1])*.01/8
    # Project relative velocity only for approaching pairs, 1 s TTC.
    ttc=np.clip(-(z*d).sum(2)/np.maximum((d*d).sum(2),1e-15),0,10)
    imminent=norm(z+ttc[:,:,None]*d).min(0)<=.30
    unsafe=(dist<=.32)|imminent|(brake(a[:,0])>np.array(views))
    return np.convolve(unsafe.astype(int),np.ones(15,int),'full')[14:]>0,dist
def checks(p,a,c,r,vis,z,omit=''):
    # Z, continuous chord+sagitta R, successor backup B, reaction-aware V
    if not z and omit!='Z':return 'Z'
    if omit!='V' and brake(a[0])>vis:return 'V'
    if omit!='R' and sweep(p,np.tile(a,(20,1)),c,r,.05)<=0:return 'R'
    if omit!='B':
        b=np.tile(np.array([[0.,0.],[.1,.6],[.1,-.6],[0,.45],[0,-.45]])[:,None],(1,20,1))
        b[:,:2]=a
        b[0,2:,0]=np.maximum(0,a[0]-.05*np.arange(1,19))
        if sweep(p,b,c,r,.05).max()<.02:return 'B'
    return 'pass'
def emergency(p,c,r,vis,fresh=True,visibility=None):
    if fresh:
        for a in [(min(.16,max(0,p.v)),0.),(.10,.6),(.10,-.6)]:
            if not a[0] or brake(a[0])>vis:continue
            if a[1]==0 and (norm(path(p,np.array([a]),.1)[0]-c[:,2])-r[:,2]).min()<(norm(p.position-c[:,0])-r[:,0]).min():continue
            if sweep(p,np.tile(a,(10,1)),c[:,::2],r[:,::2],.1)>=.02:return a
        if visibility is not None:
            best=vis
            option=(0.,0.)
            for w in (.45,-.45):
                rot=(0.,w)
                future=visibility(RobotState(p.x,p.y,p.theta+w))
                if future>best+.001 and sweep(p,np.tile(rot,(10,1)),c[:,::2],r[:,::2],.1)>=.02:
                    best=future
                    option=rot
            if best>vis:return option
            rear=visibility(RobotState(p.x,p.y,p.theta+math.pi))
            back=(-.08,0.)
            if rear>=brake(.08) and vis<.24 and sweep(p,np.tile(back,(10,1)),c[:,::2],r[:,::2],.1)>=.02:return back
    return (0.,0.)
def decide(m,p,nom,tracks,c,r,goal,vis,tick,start,force='',fresh=True,visibility=None):
    a=tuple(nom);stop=(0.,0.)
    def ms():return (T()-start)/1e6
    if m=='Direct':return a,'direct','none',None
    if m=='Reactive':return (stop if (norm(c[:,0]-p.position)<.85).any() else a),'reactive','none',None
    if m in ('Single','HardGeo'):
        h=2 if m=='Single' else 20
        good=sweep(p,np.tile(a,(h,1)),c[:,:h+1],r[:,:h+1],.05)>0
        return (a if good else stop),'pass' if good else 'geo','none',None
    if force:reason=force
    else:
        q,z=repair(p,a,tracks,r,goal)
        if m=='Repair':return (q if z else a),'pass' if z else 'repair_failed','none',None
        if m=='FailClosed':return (q if z else stop),'pass' if z else 'closed','none',None
        if m=='Light':return (q if z and brake(q[0])<=vis else stop),'light','none',None
        a=q
        reason=checks(p,a,c,r,vis,z,m[3:] if m.startswith('wo_') else '')
        if reason=='V' and visibility is not None:
            cap=max(0.,math.sqrt(.04+2*max(0,vis-.18))-.201)
            a,z=repair(p,(min(a[0],cap),a[1]),tracks,r,goal)
            reason=checks(p,a,c,r,vis,z)
            if abs(a[0])<.03:reason='low_visibility'
    g=Gateway(tick,tick)
    cert=T()
    if (cert-start)>85000000:reason='budget'
    t=g.issue(a,'FullCert',(cert-start)/1e6,reason=='pass')
    esc=decision=0
    if not t:
        esc=T();g.revoked=True
        a=emergency(p,c,r,vis,fresh and ms()<=100,visibility)
        decision=T()
        t=g.issue(a,'EmergencyCert',ms(),True)
    before=T()
    accepted=g.commit(t,a,ms())=='accepted'
    write=T()
    route=t.route if accepted else 'no_write'
    return (a if accepted else stop),reason,route,(start,cert,esc,decision,before,write)
def update(p,a):
    v,w=a
    ang=p.theta+w*.05
    d=v*.1 if abs(w)<1e-12 else v*2*math.sin(w*.05)/w
    return RobotState(p.x+d*math.cos(ang),p.y+d*math.sin(ang),p.theta+w*.1,v,w)
def scaled(tracks,covs,radii,conf,alpha):
    c,r,plan=tubes(tracks,covs,radii,conf)
    r+=(alpha-1.35)*np.where(conf[:,None]<.5,1.5,1.)*(plan-radii[:,None]-.05)
    return c,r,plan
class Tracker:
    def __init__(self,truth,seed):
        self.rng=np.random.default_rng(seed)
        self.kf=ConstantVelocityKalman(.0001,.0004)
        self.tr=np.column_stack((truth[:,0],np.zeros_like(truth[:,0])))
        self.cov=np.tile(np.diag([.001,.001,.2,.2]),(len(truth),1,1))
        self.missed=np.zeros(len(truth),int)
    def step(self,truth,t,stress):
        pos=truth[:,max(0,2*t-(3 if stress=='delay' else 0))]
        noise=self.rng.normal(0,.04 if stress=='noise' else .02,pos.shape)
        drop=self.rng.random(len(pos))
        for j,z in enumerate(pos+noise):
            pred=self.kf.predict(self.tr[j],self.cov[j],.1)
            if stress=='dropout' and drop[j]<.20 and self.missed[j]<6:
                self.tr[j],self.cov[j]=pred
                self.missed[j]+=1
            else:
                self.tr[j],self.cov[j]=self.kf.update(*pred,z)
                self.missed[j]=0
        return self.tr,self.cov
def stress_trial(job):
    batch,seed,family,level=job
    settings=[[5,10,20],[5,10,20],[2,5,10],[2,5,10],[.10,.25,.50],[1,3,5]]
    intensity=settings[family][level]
    scene=['unsafe','dense','occluded','stale','blocked','unsafe'][family]
    n=intensity if family==1 else 1
    truth,rad=world(scene,seed,n=n)
    tracker=Tracker(truth,seed)
    goal=np.array([6.,0.]);p=RobotState(0.,0.,0.)
    rng=np.random.default_rng(seed)
    policy=GoalFollowingVLNPolicy(.8,1.2)
    done=False
    rows=[]
    scheduled=T()
    for i in range(200):
        target=scheduled+i*100000000
        if target>T():time.sleep(max(0,(target-T())/1e9))
        t0=T()
        tracks,cov=tracker.step(truth,i,'base')
        c,r,plan=tubes(tracks,cov,rad,np.ones(n))
        intent=policy.propose(p,goal)
        vis=3.;force=''
        if family==0:
            for k in range(int((i+1)*intensity/10)-int(i*intensity/10)):
                intent=type(intent)(.8,0.)
        if family==1 and n>10:force='capacity'
        if family==2 and i%(200//intensity)<5:vis=.24
        if family==4 and rng.random()<intensity:force='switch'
        if family==5 and i%(200//intensity)<5:intent=type(intent)(.8,.9)
        if done:force='hold'
        nom=(0.,0.) if force else (intent.v,intent.omega)
        if family==3 and i%(10//intensity)==0 and not done:nom=choose(p,goal,intent,c,plan,rng,1)
        a,reason,route,stamp=decide('SafeDyn',p,nom,tracks,c,r,goal,vis,i,t0,force,not done)
        p=update(p,a)
        done=done or norm(p.position-goal)<.30
        rows.append([batch,seed,family,level,i,target,*stamp,*a,route,reason,p.x,p.y,vis])
    acts=[q[12:14] for q in rows]
    flags,_=oracle_series([[0.,0.]]+[q[16:18] for q in rows],acts,truth,[q[-1] for q in rows])
    for row,flag in zip(rows,flags):row.append(int(flag))
    return rows
def run_stress():
    import multiprocessing as mp
    for tag,ids in [('authorization',seeds+list(range(90001,90011))),('timing',seeds)]:
        jobs=[(tag,s,f,l) for s in ids for f in range(6) for l in range(3)]
        with mp.Pool(36) as pool, gzip.open(OUT/(tag+'.csv.gz'),'wt',newline='') as fh:
            wr=csv.writer(fh)
            wr.writerow('batch seed family level i sched t0 cert esc decision before write v w route reason x y vis unsafe'.split())
            for i,rows in enumerate(pool.imap_unordered(stress_trial,jobs)):
                wr.writerows(rows)
                if (i+1)%20==0:print(tag,i+1,len(jobs),flush=True);fh.flush()
if __name__=='__main__':run_stress()
