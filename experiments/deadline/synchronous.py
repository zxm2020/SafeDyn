"""SafeDyn timing instrumentation and paired, virtual release replay."""
from experiments.shared import *
import inspect,textwrap
class TraceGateway(Gateway):
    def issue(self,action,route,ms,passed):
        if route=='FullCert':
            log['cert']=T()
            if log['force']:passed=False
        else:log['decision']=T()
        ans=super().issue(action,route,ms,passed)
        if route=='FullCert' and ans is None:log['esc']=T()
        return ans
    def commit(self,t,a,ms):
        log['enter']=T()
        ans=self.checked(t,a,ms)
        log['write']=T() if ans=='accepted' else 0
        return ans
body=textwrap.dedent(inspect.getsource(Gateway.commit)).replace('def commit(','def checked(')
body=replace(body,'self.used=True',"log['validated']=T(); self.used=True")
exec(body,dict(vars(sys.modules['src.gateway']),T=T,log=(log:={})),ns:={})
TraceGateway.checked=ns['checked']
src=inspect.getsource(G.Pilot)
src=replace(src,'g=Gateway(i,i)','g=TraceGateway(i,i)')
src=replace(src,"if not valid:return","if not valid:log['decision']=T();return")
exec(src,dict(vars(G),TraceGateway=TraceGateway,log=log),s:={})
Pilot=s['Pilot']
def trial(job):
    batch,seed,family,level=job
    intensity=[[5,10,20],[5,10,20],[2,5,10],[2,5,10],[.10,.25,.50],[1,3,5]][family][level]
    scene=['unsafe','dense','occluded','stale','blocked','unsafe'][family]
    n=intensity if family==1 else 1
    truth,rad=world(scene,seed,n=n)
    tracker=E.Tracker(truth,seed)
    goal=np.array([6.,0.]);p=RobotState(0.,0.,0.)
    rng=np.random.default_rng(seed)
    policy=E.GoalFollowingVLNPolicy(.8,1.2)
    pilot=Pilot()
    rows=[];pts=[p.position];cmd=[];views=[]
    start=T()
    for i in range(200):
        sched=start+100000000*i
        time.sleep(max(0.,(sched-T())/1e9))
        t0=T()
        tr,cov=tracker.step(truth,i,'base')
        tr,c,r,plan=G.predict(tr,cov,rad,np.ones(n),1.35,i,'base',tracker.missed)
        intent=policy.propose(p,goal);vis=3.;force=''
        if family==0 and int((i+1)*intensity/10)>int(i*intensity/10):intent=type(intent)(.8,0.)
        if n>10:force='capacity'
        if family==2 and i%(200//intensity)<5:vis=.24
        if family==4 and rng.random()<intensity:force='switch'
        if family==5 and i%(200//intensity)<5:intent=type(intent)(.8,.9)
        nom=(intent.v,intent.omega)
        if family==3 and i%(10//intensity)==0:nom=D.choose(p,goal,intent,c,plan,rng,1)
        if norm(p.position-goal)<.3:nom=(0.,0.)
        log.clear();log['force']=force
        a,why,route,_=pilot.commit(p,goal,nom,tr,c,r,vis,i,t0)
        end=T()
        ts=[log.get(k,0) for k in ['cert','esc','decision','enter','validated','write']]
        if ts[-1]:
            assert t0<=ts[0]<=ts[3]<=ts[4]<=ts[5]<=end
            if ts[1]:assert ts[0]<=ts[1]<=ts[2]<=ts[3]
        else:assert route in ('no_write','unverified_stop')
        rows.append([batch,seed,family,level,i,sched,t0,*ts,end,*a,route,force or why,vis])
        p=update(p,a);pts.append(p.position);cmd.append(a);views.append(vis)
    unsafe,_=E.oracle_series(pts,cmd,truth,views)
    return [row+[int(flag)] for row,flag in zip(rows,unsafe)]
def release_trial(job):
    # Measured service durations. Replayed releases are counterfactual, never sent to hardware.
    seed,level=job
    n,samples=[(5,50),(10,100),(20,200),(30,400)][level]
    truth,rad=world('dense',seed,n=n);tracker=E.Tracker(truth,seed)
    p=RobotState(0.,0.,0.);goal=np.array([6.,0.]);policy=E.GoalFollowingVLNPolicy(.8,1.2)
    rng=np.random.default_rng(seed);rows=[]
    for i in range(200):
        t0=T()
        tr,cov=tracker.step(truth,i,'base')
        tr,c,r,plan=G.predict(tr,cov,rad,np.ones(n),1.35,i,'base',tracker.missed)
        intent=policy.propose(p,goal)
        # Multiple independent MPPI batches. Identical measured service across scheduling modes.
        prop=np.mean([D.choose(p,goal,intent,c,plan,rng,1) for _ in range(samples//50)],axis=0)
        q,z=D.repair(p,prop,tr,r,goal)
        good=G.predicates(p,q,tr,c,r,3.,z)=='pass'
        dur=(T()-t0)/1e6
        t1=T()
        fallback=(0.,0.);eligible=False
        for a in [(.10,.6),(.10,-.6),(0.,0.)]:
            if D.sweep(p,np.tile(a,(10,1)),c[:,::2],r[:,::2],.1)>=.02:
                fallback=a;eligible=True;break
        em=(T()-t1)/1e6
        gw=Gateway(i,i);b=T()
        ticket=gw.issue(q,'FullCert',0.,True)
        assert gw.commit(ticket,q,0.)=='accepted'
        cost=(T()-b)/1e6
        rows.append([seed,level,i,n,samples,dur,em,cost,int(good),int(eligible),*q,*fallback])
        p=update(p,(.3,0.) if p.x<5. else (0.,0.))
    return rows
def faults():
    from dataclasses import replace as edit
    rows=[]
    for case in ('missing','expired','replay','action','pose','config','accepted','revoked'):
        for i in range(2400):
            g=Gateway(i,i);q=(.18,.1)
            t=g.issue(q,'FullCert',60,True);ms=90
            if case=='missing':t=None
            if case=='expired':ms=100.01
            if case=='replay':assert g.commit(t,q,80)=='accepted'
            if case=='action':q=(.19,.1)
            if case=='pose':g.pose+=1
            if case=='config':t=edit(t,config='different')
            if case=='revoked':g.revoked=True
            ans=g.commit(t,q,ms)
            rows.append([case,i,ans,int(ans!=case)])
    with gzip.open(O/'gateway.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['case','i','outcome','error']);w.writerows(rows)
    assert not any(row[-1] for row in rows)
if __name__=='__main__':
    faults()
    if '--faults-only' in sys.argv:
        sys.exit(0)
    head='batch seed family level tick schedule t0 cert esc decision enter validated write end v w route reason vis unsafe'
    workers=int(os.environ.get('SYNC_WORKERS',32))
    for batch,ids in [('timing',seeds),('pressure',seeds+list(range(90001,90011)))]:
        jobs=[(batch,s,f,l) for s in ids for f in range(6) for l in range(3)]
        random.Random(20261223).shuffle(jobs)
        dispatch(batch,head,jobs,trial,workers)
    dispatch('service','seed level tick entities samples service emergency gateway regular_ok fallback_ok v w ev ew',[(s,l) for s in seeds for l in range(4)],release_trial,16)
    print('timing_complete')
