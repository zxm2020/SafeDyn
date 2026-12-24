"""Simulation trials in the validation-split Habitat navmesh, dynamic 2-D local clock."""
from src.engine import *
from multiprocessing import Pool
import habitat_sim as hs
import csv,gzip
from src.digital import choose_weighted
etp={int(row['idx']):int(row['clean']) for row in read('etp')}
def policy_start(route_id,route,p):
    k=etp[route_id]
    if k==0:return 0.,0.
    x,y,z,w=route['start_rotation']
    # Habitat camera looks down -Z. Project its heading to the local XZ tangent.
    heading=math.atan2(2*(x*x+y*y)-1,-2*(x*z+w*y))-(k-1)*math.pi/6
    err=(heading-p+math.pi)%(2*math.pi)-math.pi
    return .8*max(0.,math.cos(err)),float(np.clip(2*err,-1.2,1.2))
@lru_cache(20)
def mesh(scene):
    pf=hs.PathFinder()
    assert pf.load_nav_mesh(str((Path('src/ETPNav/data/scene_datasets')/scene).with_suffix('.navmesh')))
    return pf
class Env:
    def __init__(self,route):
        self.pf=mesh(route['scene_id'])
        self.xyz=np.array(self.pf.snap_point(route['start_position']))
        self.goal=self.pf.snap_point(route['goals'][0]['position'])
        self.distance,self.guide=self.distance_goal()
        self.start=self.distance
        self.rot=math.atan2(*self.guide[::-1])
        self.origin=self.xyz[[0,2]]
        self.M=np.array([[math.cos(self.rot),-math.sin(self.rot)],[math.sin(self.rot),math.cos(self.rot)]])
    def distance_goal(self):
        q=hs.ShortestPath();q.requested_start=self.xyz;q.requested_end=self.goal
        if not self.pf.find_path(q):raise ValueError('Disconnected route')
        vec=np.array(q.points[min(1,len(q.points)-1)])[[0,2]]-self.xyz[[0,2]]
        return q.geodesic_distance,vec
    def advance(self,p,a):
        s=update(p,a)
        target=self.xyz.copy()
        target[[0,2]]=self.origin+self.M@s.position
        self.xyz=np.array(self.pf.try_step(self.xyz,target))
        self.distance,self.guide=self.distance_goal()
        return RobotState(*(self.M.T@(self.xyz[[0,2]]-self.origin)),s.theta,s.v,s.omega)
    def target(self,p):
        v=self.M.T@self.guide
        return p.position+v/max(norm(v),1e-6)*min(self.distance,3.)
    def visible(self,p):
        direction=np.array([math.cos(p.theta),math.sin(p.theta)])
        z=self.xyz.copy();z[[0,2]]+=self.M@direction*3
        return min(3.,float(norm(np.array(self.pf.try_step_no_sliding(self.xyz,z))-self.xyz))+.18)
def episodes(job):
    stage,group,seed,name,m,idx,src,alpha,stress,weight=job
    low=stage=='low'
    route=routes[group][idx]
    env=Env(route)
    true,rad=world(name,seed,low=low)
    p=RobotState(0.,0.,0.)
    tracker=Tracker(true,seed)
    policy=GoalFollowingVLNPolicy(.8,1.2)
    rng=np.random.default_rng(seed)
    steps=[];points=[p.position];pr=[0.]
    side=1 if seed%2 else -1
    severity=seed%3
    last=[];rejects=0;holds=0
    for i in range(500):
        begin=T()
        goal=env.target(p)
        tracks,cov=tracker.step(true,i,stress)
        conf=np.where((norm(tracks[:,:2]-p.position)<1.5)&(stress=='confidence'),.35,1.)
        c,r,plan=scaled(tracks,cov,rad,conf,alpha)
        vis=env.visible(p)
        if name=='occluded' and i<[3,5,8][severity]:vis=[.55,.40,.26][severity]
        intent=policy.propose(p,goal)
        if group=='eval' and i<5:
            intent=type(intent)(*policy_start(idx,route,env.rot+p.theta))
        raw=(intent.v,intent.omega)
        if stage in ['main','exempt']:
            if src==0 and rng.random()<[.10,.25,.50][severity]:raw=(.8,0.)
            if src==1:
                raw=choose(p,goal,intent,c,plan,rng,side)
            if src==2 and last:raw=last[max(0,len(last)-[2,3,6][severity])]
            if src==3:
                raw=choose(p,goal,intent,c,plan*[.8,.6,.4][severity],rng,side)
            if src==4:
                raw=(.16,(-.60 if tracks[0,1]+[.10,.25,.50][severity]>p.y else .60)) if rejects else raw
        last.append((intent.v,intent.omega))
        nom=raw
        if m in ('SafeDyn','Fixed','Tuned'):
            radius=plan if m=='SafeDyn' else r
            nom=choose_weighted(p,goal,type(intent)(*raw),c,radius,rng,side,weight)
        a,reason,auth,stamp=decide('Direct' if m=='Exempt' else m,p,nom,tracks,c,r,goal,vis,i,begin,visibility=env.visible)
        holds=holds+1 if auth=='no_write' else 0
        if reason!='pass':rejects+=1
        if rejects>=3:side=-side;rejects=0
        hit=norm(c[:,1:]-true[:,2*i+1:2*i+21])<=r[:,1:]-rad[:,None]
        potential=independent(p,raw,true[:,2*i:2*i+31],vis)
        # Safe non-stop alternatives for recovery diagnostics.
        alt=any(not independent(p,b,true[:,2*i:2*i+31],vis) for b in [(.10,.6),(.10,-.6),(.16,0.)]) if reason!='pass' or i==499 else False
        nxt=env.advance(p,a)
        points.append(nxt.position)
        pr.append(float(np.clip(1-env.distance/max(env.start,1e-6),0,1)))
        motion_vis=env.visible(RobotState(p.x,p.y,p.theta+math.pi)) if a[0]<0 else vis
        steps.append([*raw,*a,motion_vis,reason,auth,int(potential),int(hit.sum()),hit.size,float(np.mean(r[:,1:])),int(alt),*nxt.position,pr[-1]])
        p=nxt
        if env.distance<=.30 or norm(p.position-true[:,2*i+2]).min()<=.30 or holds>=3:break
    u=np.array([v[2:4] for v in steps])
    unsafe,dist=oracle_series(points,u,true,[v[4] for v in steps])
    motion=(np.abs(u)>.001).any(1)
    valid=np.array([v[6] in ('FullCert','EmergencyCert') for v in steps])
    joint=np.array([v[8]==v[9] for v in steps])
    total=len(steps)
    def slow(k):
        if total<k:return False
        return bool(((np.convolve((abs(u[:,0])<.03).astype(int),np.ones(k),'valid')==k)&(np.subtract(pr[k:],pr[:-k])<.01)).any())
    eligible=recovered=0;active=available=False
    for k,v in enumerate(steps):
        if v[5]!='pass':active=True
        if active:
            if v[11] and not available:eligible+=1;available=True
            if available and v[6]=='FullCert' and motion[k] and not unsafe[k]:
                recovered+=1;active=available=False
    key=f'{stage}_{seed}_{name}_{m}_{idx}_{src}_{alpha}_{stress}_{weight}'
    with gzip.open(OUT/'steps'/f'{key}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow('raw_v raw_w v w vis reason path proposed_unsafe covered cells radius alternative x y progress unsafe min_dist'.split())
        for v,flag,d in zip(steps,unsafe,dist):w.writerow([*v,int(flag),d])
    def count(route):
        mask=np.array([v[6]==route for v in steps])
        return int(mask.sum()),int((mask&unsafe).sum())
    return [*job,total,pr[-1],int(slow(30)),int(slow(100) or (total==500 and steps[-1][11] and env.distance>.30)),eligible,recovered,int(dist.min()<=.30),int(motion.sum()),int((motion&~valid).sum()),int(valid.sum()),int((valid&unsafe).sum()),*count('FullCert'),*count('EmergencyCert'),sum(v[8] for v in steps),sum(v[9] for v in steps),joint.sum(),(joint&valid).sum(),int(joint.all()),np.mean([v[10] for v in steps]),sum(v[5]!='pass' or v[2]<v[0]-.01 for v in steps),sum(v[6]=='no_write' for v in steps)]
header='stage group seed scene method idx source alpha stress weight steps progress freeze timeout eligible recovered collision motion uexec auth fcs full full_fcs emergency emergency_fcs covered cells joint joint_auth episode_covered radius slow no_write'.split()
def dispatch(jobs,tag,func,head,workers=20):
    print('starting',tag,len(jobs),flush=True)
    with Pool(workers) as pool,(OUT/(tag+'.csv')).open('w',newline='') as fh:
        w=csv.writer(fh);w.writerow(head)
        for i,row in enumerate(pool.imap_unordered(func,jobs)):
            if func==episodes:w.writerow(row)
            else:w.writerows(row)
            if (i+1)%100==0:fh.flush();print(tag,i+1,len(jobs),flush=True)
    print('finished',tag,flush=True)
def fixed(job):
    tag,seed,name,src,rep=job
    rng=np.random.default_rng(seed+rep*973+src*10000+cases.index(name)*50000)
    methods_here=methods if tag=='fixed' else ['Repair','FailClosed','wo_Z','wo_R','wo_B','wo_V','SafeDyn']
    b=[]
    for k in range(10 if tag=='fixed' else 1):
        truth,rad=world(name,int(rng.integers(1,2**30)))
        j=int(rng.integers(0,28))
        true=truth[:,j*2:j*2+31].copy()
        p=RobotState(j*.05,0.,0.,.55)
        if tag!='fixed':
            # Target a near interaction while retaining independent future motion.
            true[:,:,0]+=p.x+rng.uniform(.62,1.6)-true[0,0,0]
            true[:,:,1]+=rng.uniform(-.45,.45)-true[0,0,1]
        tracks=np.column_stack((true[:,0]+rng.normal(0,.03,(len(rad),2)),(true[:,1]-true[:,0])/.05+rng.normal(0,.07,(len(rad),2))))
        cov=np.tile(np.eye(4)*.005,(len(rad),1,1))
        c,r,plan=tubes(tracks,cov,rad,np.ones(len(rad)))
        goal=p.position+[4.,0.]
        vis=rng.uniform(.2,.65) if name in ('occluded','sudden') else 3.
        intent=GoalFollowingVLNPolicy(.8,1.2).propose(p,goal)
        a=(.8,0.)
        if src==1:a=choose(p,goal,intent,c,plan,rng,1)
        if src==2:a=(.62,rng.uniform(-.8,.8))
        if src==3:a=choose(p,goal,intent,c,.6*plan,rng,-1)
        if src==4:a=(.16,rng.choice([-.6,.6]))
        if tag!='fixed':a=(rng.uniform(.4,.8),rng.uniform(-.6,.6))
        unsafe=independent(p,a,true,vis)
        for m in methods_here:
            if not unsafe and tag=='fixed':
                if m=='Direct':b.append([*job,k,m,*a,0,None,None,None,None,None,None])
                continue
            start=T()
            v,reason,route,_=decide(m,p,a,tracks,c,r,goal,vis,k,start)
            # Counterfactual post-commit trajectory: first action, then brake on conflict.
            q=p;points=[q.position];cmds=[]
            for h in range(15):
                if h==0:u=v
                elif m=='Direct':u=v
                else:
                    planned=c[:,min(2*h,20)]
                    danger=(norm(q.position-planned)<1.0).any() or brake(q.v)>vis
                    u=(max(0,q.v-.1),q.omega) if danger else v
                q=update(q,u);points.append(q.position);cmds.append(u)
            actual=oracle_series(points,cmds,true,[vis]*15)[0][0]
            b.append([*job,k,m,*a,int(unsafe),*v,int(np.allclose(a,v,rtol=0,atol=1e-5)),int(actual),reason,route])
    return b
fixed_header='stage seed scene source rep sample method raw_v raw_w unsafe v w unchanged actual reason route'.split()
def run(tag):
    (OUT/'steps').mkdir(exist_ok=True)
    if tag=='replay':
        dispatch([('ablate',s,sc,0,k) for s in seeds for sc in RISK for k in range(20)],'ablate',fixed,fixed_header)
        dispatch([('fixed',s,sc,j,0) for s in seeds for sc in cases for j in range(5)],'fixed',fixed,fixed_header)
        return
    cal=list(range(51001,51021))
    if tag=='coverage':
        for group,ids in [('cal',cal),('eval',seeds)]:
            jobs=[('coverage',group,s,cases[j],'SafeDyn',(a*8+j)%len(routes[group]),0,alpha,'base',1.) for a,s in enumerate(ids) for j in range(8) for alpha in [1.1,1.2,1.3,1.35,1.5,1.7]]
            dispatch(jobs,'coverage_'+group,episodes,header)
        dispatch([('tracking','eval',s,cases[j],'SafeDyn',(a*8+j)%160,0,1.35,stress,1.) for a,s in enumerate(seeds) for j in range(8) for stress in ['noise','dropout','confidence','delay']],'tracking',episodes,header)
    if tag=='planning':
        scenes=['dense','narrow','blocked']
        dispatch([('tune','cal',s,sc,'Tuned',(a*3+j)%15,0,1.35,'base',w) for a,s in enumerate(cal) for j,sc in enumerate(scenes) for w in [1.,.75,.50,.35,.20]],'tune',episodes,header)
        dispatch([(batch,'eval',s,sc,m,(a*3+j)%160,0,1.35,'base',.5 if m=='Tuned' else 1.) for batch in ['planning','low'] for a,s in enumerate(seeds) for j,sc in enumerate(scenes) for m in ['Fixed','Tuned','SafeDyn']],'planning',episodes,header)
    if tag=='main':
        dispatch([('main','eval',s,sc,m,(a*50+j*5+src)%160,src,1.35,'base',1.) for a,s in enumerate(seeds) for j,sc in enumerate(cases) for src in range(5) for m in methods+['Exempt']],'main',episodes,header,24)
if __name__=='__main__':
    (OUT/'steps').mkdir(exist_ok=True)
    if sys.argv[1]=='smoke':
        for gr in ['eval','cal']:
            print(episodes(('probe',gr,1009,'dense','SafeDyn',0,0,1.35,'base',1.)))
        print(fixed(('ablate',1009,'dense',0,1))[0])
    else:
        for tag in sys.argv[1:]:run(tag)
