"""Supplementary wall-clock injection check on a simulation-only publication queue.
Four policies have identical input snapshots. No robot driver or external interface.
"""
from experiments.shared import *
from concurrent.futures import ThreadPoolExecutor,TimeoutError
from experiments.deadline.synchronous_report import save,read,quant
MODES=['Synchronous','TimeoutStop','EmergencyOnly','Full']
def regular(job):
    p,goal,tr,c,r,plan,intent,batches,seed,jitter=job
    rng=np.random.default_rng(seed)
    start=T()
    nom=np.mean([D.choose(p,goal,intent,c,plan,rng,1) for _ in range(batches)],axis=0)
    q,z=D.repair(p,nom,tr,r,goal)
    ok=G.predicates(p,q,tr,c,r,3.,z)=='pass'
    computed=T()
    if jitter:time.sleep(jitter/1000)
    return q,ok,start,computed,T()
def fallback(p,c,r):
    for q in ((.1,.6),(.1,-.6),(0.,0.)):
        if D.sweep(p,np.tile(q,(10,1)),c[:,::2],r[:,::2],.1)>=.02:return q
def run(job):
    seed,mode,level,delay=job
    n,k=[(5,1),(10,2),(20,4),(30,8)][level]
    truth,rad=world('dense',seed,n=n)
    sensor=E.Tracker(truth,seed);goal=np.array([6.,0.])
    policy=E.GoalFollowingVLNPolicy(.8,1.2)
    rows=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(T).result()
        base=T()
        for tick in range(8):
            # Four approach and four far-from-crossing snapshots use matched state histories.
            i=tick*6
            for it in range(max(0,i-5),i+1):tr,cov=sensor.step(truth,it,'base')
            tr,c,r,plan=G.predict(tr,cov,rad,np.ones(n),1.35,i,'base',sensor.missed)
            p=RobotState(i*.04,0.,0.)
            intent=policy.propose(p,goal)
            sched=base+tick*100000000
            time.sleep(max(0,(sched-T())/1e9))
            t0=T()
            future=pool.submit(regular,(p,goal,tr,c,r,plan,intent,k,seed+tick,delay))
            result=None
            try:result=future.result(None if mode=='Synchronous' else max(0,(t0+85000000-T())/1e9))
            except TimeoutError:pass
            esc=decision=write=0;action=None;route='missing'
            # A simulated single-use mailbox. Only the synchronous arm allows late publication.
            slot=[]
            def publish(a,kind):
                nonlocal write,action,route
                if a is None or slot:return
                if mode!='Synchronous' and T()-t0>100000000:return
                slot.append((tick,a,kind));write=T();action=a;route=kind
            if mode=='Synchronous':
                publish(result[0] if result[1] else (0.,0.),'regular' if result[1] else 'stop')
            elif result is not None and result[1] and T()-t0<=85000000:
                publish(result[0],'regular')
            else:
                esc=T()
                em=(0.,0.) if mode=='TimeoutStop' else fallback(p,c,r)
                decision=T()
                if mode=='EmergencyOnly' and future.done() and future.result()[1]:
                    publish(future.result()[0],'late_regular')
                publish(em,'stop' if mode=='TimeoutStop' else 'emergency')
                if mode=='EmergencyOnly' and not slot:
                    try:
                        q=future.result(max(0,(t0+100000000-T())/1e9))
                        if q[1]:publish(q[0],'late_regular')
                    except TimeoutError:pass
            a,ok,start,computed,ready=future.result()
            motion=int(action is not None and max(map(abs,action))>.001)
            assert len(slot)<=1
            rows.append([seed,mode,level,delay,tick,n,k*50,sched,t0,start,computed,ready,esc,decision,write,int(ok),route,motion])
    return rows
if __name__=='__main__':
    jobs=[(s,m,l,d) for s in seeds for m in MODES for l in range(4) for d in [0,20,50,100]]
    random.Random(20261223).shuffle(jobs)
    dispatch('live','seed mode level delay tick n candidates scheduled t0 started computed ready esc decision write regular_ok route motion',jobs,run,20)
    df=read('live')
    assert len(df)==15360 and df.groupby(['seed','level','delay','tick'])['mode'].nunique().eq(4).all()
    rows=[]
    for (m,l,d),q in df.groupby(['mode','level','delay']):
        ok=q.write>0;late=ok&(q.write-q.t0>100000000)
        r=dict(mode=m,level=l,delay=d,n=len(q),written=ok.sum(),late=late.sum(),missing=(~ok).sum(),expired_won=(q.route=='late_regular').sum(),late_candidate=((q.ready-q.t0>85000000)&(q.regular_ok==1)).sum(),ontime_motion=((q.motion==1)&~late).sum())
        quant(r,'write',(q.write[ok]-q.t0[ok])/1e6)
        quant(r,'work',(q.computed-q.started)/1e6);rows.append(r)
    save('5-25_live',rows)
    print('live_verified',flush=True)
