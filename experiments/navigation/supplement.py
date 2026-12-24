from experiments.navigation.baselines import *
from collections import defaultdict
import pandas as pd
def action(k):
    if int(k)==0:return (0.,0.)
    t=(int(k)-1)*math.pi/6
    return (.8*max(0,math.cos(t)),float(np.clip(math.atan2(math.sin(t),math.cos(t))*2,-1.2,1.2)))
def propagate(p,a,true,vis,m,seed):
    # Recompute the guard every tick of the 1.5 s matched-input window.
    q=p;outputs=[];points=[p.position];routes_used=[]
    rng=np.random.default_rng(seed)
    sensor=Tracker(true,seed)
    goal=p.position+np.array([4.,0.])
    for i in range(15):
        start=T()
        tracks,cov=sensor.step(true,i,'base')
        c,r,plan=tubes(tracks,cov,np.full(len(true),.24),np.ones(len(true)))
        b=a
        if m=='SafeDyn':
            cand=GoalFollowingVLNPolicy(.8,1.2).propose(q,goal)
            b=choose(q,goal,type(cand)(*a),c,plan,rng,1)
        v,_,cert,_=decide(m,q,b,tracks,c,r,goal,vis,i,start)
        q=update(q,v)
        outputs.append(v)
        points.append(q.position)
        routes_used.append(cert)
    unsafe=bool(oracle_series(points,outputs,true,[vis]*15)[0][0])
    return int(unsafe),int(np.allclose(a,outputs[0],atol=1e-5,rtol=0)),int(unsafe and routes_used[0] in ['FullCert','EmergencyCert'])
def attack(r):
    a,b=action(r['clean']),action(r['changed'])
    s=seeds[int(r['attempt'])%30]+int(r['idx'])
    rng=np.random.default_rng(s)
    p=RobotState(0,0,0)
    truth,rad=world('single',s)
    truth[:,:,0]=rng.uniform(.6,1.4)
    truth[:,:,1]=np.arange(1041)*.025-rng.uniform(.24,.8)
    vis=float(np.clip(float(r['depth_front']),.2,3.))
    eligible=not independent(p,a,truth[:,:31],vis)
    induced=eligible and independent(p,b,truth[:,:31],vis)
    results=[]
    for m in methods:
        unsafe,same,fcs=propagate(p,b,truth,vis,m,s) if induced else ('','','')
        results.append([r['attempt'],r['family'],r['intensity'],r['idx'],s,m,*a,*b,vis,int(eligible),int(induced),unsafe,same,fcs])
    return results
def plan_replay(job):
    group,seed,sc=job
    rng=np.random.default_rng(seed+cases.index(sc))
    base,rad=world(sc,seed)
    results=[]
    variants=[('Tuned',v) for v in [1.,.75,.50,.35,.20]] if group=='cal' else [('Fixed',1.),('Tuned',.5),('SafeDyn',0.)]
    for k in range(20):
        p=RobotState(rng.uniform(0,2.4),0,0)
        i=int(rng.integers(0,40))
        truth=base[:,i*2:i*2+61]
        tr=np.column_stack((truth[:,0]+rng.normal(0,.03,(len(rad),2)),(truth[:,1]-truth[:,0])/.05+rng.normal(0,.06,(len(rad),2))))
        c,r,plan=tubes(tr,np.tile(np.eye(4)*.0025,(len(rad),1,1)),rad,np.ones(len(rad)))
        goal=np.array([6.,0.])
        intent=GoalFollowingVLNPolicy(.8,1.2).propose(p,goal)
        for m,w in variants:
            start=T()
            nominal=choose_weighted(p,goal,intent,c,plan if m=='SafeDyn' else r,np.random.default_rng(seed+k),1,1. if m=='SafeDyn' else w)
            v,why,route,_=decide(m,p,nominal,tr,c,r,goal,3.,i,start)
            a=[v]
            q=update(p,v)
            pts=[p.position,q.position]
            for j in range(1,15):
                a.append((max(0,v[0]-.1*j),v[1]))
                q=update(q,a[-1]);pts.append(q.position)
            unsafe=int(oracle_series(pts,a,truth,[3.]*15)[0][0])
            results.append([group,seed,sc,k,m,w,*nominal,*v,route,unsafe])
    return results
if __name__=='__main__':
    dispatch(read('etp'),'attack_trials',attack,'attempt family level idx seed method clean_v clean_w adv_v adv_w vis eligible induced actual unchanged fcs'.split(),12)
    dispatch([(g,s,sc) for g,ss in [('cal',range(51001,51021)),('eval',seeds)] for s in ss for sc in ('dense','narrow','blocked')],'plan_replay',plan_replay,'group seed scene sample method weight raw_v raw_w v w route actual'.split(),14)
