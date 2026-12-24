from experiments.deadline.authorization import *
import csv,gzip,random,hashlib
from multiprocessing import Pool
HEAD="arm cohort seed family level tick schedule t0 cert esc decision enter validated write end v w path reason miss preventive x y goal_dist vis unsafe clearance".split()
def episode(job):
    arm,cohort,seed,family,level=job
    intensity=[[5,10,20],[5,10,20],[2,5,10],[2,5,10],[.10,.25,.50],[1,3,5]][family][level]
    scene=['unsafe','dense','occluded','stale','blocked','unsafe'][family]
    n=intensity if family==1 else 1
    truth,rad=world(scene,seed,n=n);tracker=E.Tracker(truth,seed)
    goal=np.array([6.,0.]);p=RobotState(0.,0.,0.)
    rng=np.random.default_rng(seed);policy=E.GoalFollowingVLNPolicy(.8,1.2)
    rows=[];pts=[p.position];cmd=[];views=[]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(T).result()
        pilot=V.Pilot();mgr=Manager(pool,arm=='Reserve')
        start=T()
        for i in range(200):
            sched=start+100000000*i
            time.sleep(max(0.,(sched-T())/1e9));t0=T()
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
            if arm=='Synchronous':
                V.log.clear();V.log['force']=force
                a,why,route,_=pilot.commit(p,goal,nom,tr,c,r,vis,i,t0)
                ts=[V.log.get(k,0) for k in ['cert','esc','decision','enter','validated','write']]
                miss='none' if ts[-1] else route
                why=force or why;triggered=0
            else:a,route,why,miss,ts,triggered,_=mgr.tick(p,goal,nom,tr,c,r,vis,i,t0,force)
            end=T()
            assert not ts[-1] or t0<=ts[3]<=ts[4]<=ts[5]<=end
            assert ts[-1] or a==(0.,0.)
            if ts[1] and ts[-1]:assert ts[1]<=ts[2]<=ts[3]
            p=update(p,a)
            rows.append([*job,i,sched,t0,*ts,end,*a,route,why,miss,triggered,p.x,p.y,norm(goal-p.position),vis])
            pts.append(p.position);cmd.append(a);views.append(vis)
    unsafe,dist=E.oracle_series(pts,cmd,truth,views)
    return [row+[int(flag),d] for row,flag,d in zip(rows,unsafe,dist)]
def batch(label,jobs):
    random.Random(20261223).shuffle(jobs)
    print(label,len(jobs),'started',flush=True)
    dst=OUT/'data'/(label+'.csv.gz')
    with Pool(int(os.getenv('DEADLINE_WORKERS',64))) as pool,gzip.open(dst.with_suffix('.part'),'wt',newline='',compresslevel=2) as file:
        w=csv.writer(file);w.writerow(HEAD)
        for j,rows in enumerate(pool.imap_unordered(episode,jobs),1):
            assert len(rows)==200 and all(len(row)==len(HEAD) for row in rows)
            w.writerows(rows)
            if j%100==0:print(label,j,len(jobs),flush=True)
    dst.with_suffix('.part').replace(dst)
    print(label,'done',flush=True)
if __name__=='__main__':
    for co,ss in [('original',seeds),('fresh',list(range(121001,121011)))]:
        batch(co,[(a,co,s,f,l) for a in ('Synchronous','Clock','Reserve') for s in ss for f in range(6) for l in range(3)])
    print('complete')
