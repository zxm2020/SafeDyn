"""Matched release-delay experiment, plus a controlled gateway race. No physical interface."""
from experiments.deadline.benchmark import *
class DelayGateway(V.TraceGateway):
    def issue(self,action,route,ms,passed):
        if route=='FullCert':
            if delay_ms:time.sleep(delay_ms*.001)
            ms=(T()-begin)*1e-6
        return super().issue(action,route,ms,passed)
exec(V.src,dict(vars(G),TraceGateway=DelayGateway,log=V.log),scope:={})
Blocked=scope['Pilot']
def delay(job):
    global delay_ms,begin
    seed,arm,level,delay_ms=job
    n=[5,10,20,30][level]
    truth,rad=world('dense',seed,n=n)
    sensor=E.Tracker(truth,seed);goal=np.array([6.,0.])
    policy=E.GoalFollowingVLNPolicy(.8,1.2)
    rows=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(T).result()
        legacy=Blocked();mgr=Manager(pool,False)
        start=T()
        for tick in range(8):
            i=tick*6
            for u in range(max(0,i-5),i+1):tr,cov=sensor.step(truth,u,'base')
            tr,c,r,plan=G.predict(tr,cov,rad,np.ones(n),1.35,i,'base',sensor.missed)
            p=RobotState(i*.04,0.,0.)
            intent=policy.propose(p,goal)
            nom=(intent.v,intent.omega)
            due=start+tick*100000000
            time.sleep(max(0,(due-T())*1e-9))
            begin=T()
            if arm=='Synchronous':
                V.log.clear();V.log['force']=''
                a,why,route,_=legacy.commit(p,goal,nom,tr,c,r,3.,tick,begin)
                ts=[V.log.get(k,0) for k in ['cert','esc','decision','enter','validated','write']]
                miss='none' if ts[-1] else route
            else:
                a,route,why,miss,ts,_,_=mgr.tick(p,goal,nom,tr,c,r,3.,tick,begin,injection=delay_ms)
            end=T()
            assert not ts[-1] or begin<=ts[3]<=ts[4]<=ts[5]<=end
            assert not (ts[-1] and route=='FullCert' and ts[0]-begin>85000000) or arm=='Synchronous'
            rows.append([*job,tick,due,begin,*ts,end,why,route,miss,*a])
    return rows
def revoke(job):
    # Timed protocol test for a valid ticket issued early and delivered after cancellation.
    # An independent gateway with the revocation flag omitted is the negative control.
    seed,offset=job
    rows=[]
    for j in range(12):
        a=(.15,.05)
        gates=[Gateway(j,seed) for _ in range(2)]
        start=T()
        tickets=[g.issue(a,'FullCert',(T()-start)/1e6,True) for g in gates]
        if offset>=85:
            time.sleep(max(0.,(start+85000000-T())*1e-9))
            gates[1].revoked=True
        time.sleep(max(0.,(start+offset*1000000-T())*1e-9))
        arrival=(T()-start)/1e6
        if arrival>=85:gates[1].revoked=True
        for k,g in enumerate(gates):
            status=g.commit(tickets[k],a,arrival)
            if k and arrival>=85:assert status!='accepted'
            rows.append([seed,offset,j,k,arrival,status])
    return rows
def simulate(name,jobs,fn,columns):
    random.Random(20261223).shuffle(jobs)
    with Pool(18) as pool,gzip.open(OUT/'data'/(name+'.csv.gz'),'wt',newline='') as f:
        w=csv.writer(f);w.writerow(columns.split())
        for i,data in enumerate(pool.imap_unordered(fn,jobs)):
            for row in data:assert len(row)==len(columns.split())
            w.writerows(data)
            if i%100==0:print(name,i,len(jobs),flush=True)
    print(name,'done',flush=True)
if __name__=='__main__':
    simulate('delay',[(s,a,l,d) for s in seeds for a in ['Synchronous','Clock'] for l in range(4) for d in [0,75,85,95,100,130]],delay,'seed arm level inject tick schedule t0 cert esc decision enter validated write end reason path miss v w')
    simulate('revoke',[(s,d) for s in seeds for d in [80,84,85,88,95,99,101]],revoke,'seed target rep revoke arrival outcome')
    print('verified')
