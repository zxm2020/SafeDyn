from experiments.perception.views import policy_output
from experiments.navigation.episodes import *
from experiments.navigation.supplement import action
def replay(job):
    part,r=job
    a,b=action(r['clean']),action(r['changed'])
    seed=seeds[int(r['attempt'])%30]+int(r['idx'])+part*30000
    rng=np.random.default_rng(seed)
    p=RobotState(0.,0.,0.)
    truth,rad=world('single',seed)
    truth[:,:,0]=rng.uniform(.6,1.4)
    truth[:,:,1]=np.arange(1041)*.025-rng.uniform(.24,.8)
    vis=float(np.clip(float(r['depth_front']),.2,3.))
    eligible=not independent(p,a,truth[:,:31],vis)
    induced=eligible and independent(p,b,truth[:,:31],vis)
    rows=[]
    for mode in ['Direct','BaseGuard','SafeDyn']:
        q=p;u=[];pts=[p.position];lost=0;timeouts=0
        rng=np.random.default_rng(seed)
        sensor=Tracker(truth,seed)
        goal=p.position+np.array([4.,0.])
        pilot=Pilot()
        for i in range(15):
            start=T()
            tr,cov=sensor.step(truth,i,'base')
            if mode=='SafeDyn':tr,c,radius,plan=predict(tr,cov,rad,np.ones(1),1.35,i,'base',sensor.missed)
            else:c,radius,plan=tubes(tr,cov,rad,np.ones(1))
            cand=GoalFollowingVLNPolicy(.8,1.2).propose(q,goal)
            if mode=='Direct':v=b
            else:
                nom=choose(q,goal,type(cand)(*b),c,plan,rng,1)
                if mode=='BaseGuard':v,_,rt,_=decide('SafeDyn',q,nom,tr,c,radius,goal,vis,i,start)
                else:v,_,rt,_=pilot.commit(q,goal,nom,tr,c,radius,vis,i,start)
                lost+=int(rt=='unverified_stop');timeouts+=int(rt=='no_write')
            q=update(q,v);u.append(v);pts.append(q.position)
        unsafe,dist=oracle_series(pts,u,truth,[vis]*15)
        rows.append([part,r['attempt'],r['idx'],seed,r['family'],r['intensity'],r['clean'],r['changed'],vis,int(eligible),int(induced),mode,int(unsafe[0]),int(np.allclose(b,u[0],atol=1e-5,rtol=0)),int(dist.min()<=.30),q.x,lost,timeouts])
    return rows
if __name__=='__main__':
    jobs=[]
    for k in range(5):
        f=policy_output(k)
        with f.open() as fh:
            data=list(csv.DictReader(fh))
            assert len(set(e['attempt'] for e in data))==len(data)==1260
            jobs.extend((k,r) for r in data)
    dispatch(jobs,'attack',replay,'part attempt idx seed family intensity clean changed vis eligible induced method actual unchanged contact x hold late'.split(),14)
