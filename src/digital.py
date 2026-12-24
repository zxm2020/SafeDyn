"""Planar sanity experiment for chapter 5. No hardware, images or ETPNav inference."""
from src.common import OUT,save,blocks
from src.gateway import Gateway
import time,csv,math
import numpy as np
from scipy import sparse
import osqp
from src.guard.safe_dyn_vln_guard.envs.scenarios import make_scenario
from src.guard.safe_dyn_vln_guard.tracking.kalman import ConstantVelocityKalman
from src.guard.safe_dyn_vln_guard.policies.base_policy import GoalFollowingVLNPolicy
from src.guard.safe_dyn_vln_guard.core.types import RobotState

def norm(x):return np.linalg.norm(x,axis=-1)

def path(p,U,dt):
    # Exact integration of each constant unicycle control, including w=0.
    a=U[...,1]*dt
    mid=p.theta+np.cumsum(a,axis=-1)-a/2
    d=U[...,0]*dt*np.sinc(a/(2*np.pi))
    return p.position+np.cumsum(np.stack((d*np.cos(mid),d*np.sin(mid)),axis=-1),axis=-2)

def tubes(tracks,covs,radii,conf):
    t=np.arange(21)*.05
    c=tracks[:,None,:2]+tracks[:,None,2:]*t[:,None]
    # Isotropic position/velocity process, zero additional noise within one forecast.
    sig=np.sqrt(covs[:,0,0,None]+2*t*covs[:,0,2,None]+t*t*covs[:,2,2,None])
    cert=radii[:,None]+np.where(conf[:,None]<.5,1.5,1.)*1.35*sig+.12+.25*norm(tracks[:,2:])[:,None]
    plan=radii[:,None]+sig+.05
    assert np.all(plan<=cert)
    return c,cert,plan

def choose(p,goal,intent,c,r,rng,side):
    u=rng.normal([intent.v,intent.omega],[.22,.45],(50,10,2))
    u[:15,:,1]+=0.55*side
    u[15:25,:,1]-=0.55*side
    u[25:30,:,0]*=.15
    u=np.clip(u,[0,-1.2],[.8,1.2])
    xy=path(p,u,.1)
    gap=(norm(xy[:,None]-c[None,:,2::2])-.25-r[None,:,2::2]).min(axis=1)
    cost=norm(xy[:,-1]-goal)**2+6*(np.maximum(.2-gap,0)**2).sum(axis=1)
    cost+=.15*np.exp(-4*np.maximum(gap,0)).sum(axis=1)+.05*(np.diff(u,axis=1)**2).sum(axis=(1,2))
    cost+=.2*(np.maximum(-side*xy[:,:,1],0)**2).sum(axis=1)+.03*(u[:,:,0]<.05).sum(axis=1)
    w=np.exp(cost.min()-cost)
    return np.average(u[:,0,:],weights=w,axis=0)

def repair(p,nom,tracks,r,goal):
    # Eq. 5-14/15. Treat all tracks as urgent. [v,omega,delta_1..n,sigma]
    n=len(tracks)
    direction=np.array([math.cos(p.theta),math.sin(p.theta)])
    q=p.position-tracks[:,:2]
    h=(q*q).sum(1)-(.25+r[:,0])**2
    a=2*(q@direction)
    b=2*(q*tracks[:,2:]).sum(1)-2*h
    e=p.position-goal
    A=np.eye(n+3)
    C=np.zeros((n+1,n+3))
    C[:-1,0]=a
    C[:-1,2:-1]=np.eye(n)
    C[-1,0]=-e@direction
    C[-1,-1]=1
    qp=osqp.OSQP()
    qp.setup(P=sparse.diags([1,.25]+[200.]*n+[.1],format='csc'),
             q=np.r_[-nom[0],-.25*nom[1],np.zeros(n+1)],
             A=sparse.csc_matrix(np.vstack((A,C))),
             l=np.r_[0,-1.2,np.zeros(n+1),b,.1*(e@e)],
             u=np.r_[.8,1.2,np.full(2*n+2,np.inf)],verbose=False,
             eps_abs=1e-4,eps_rel=1e-4,max_iter=1000)
    sol=qp.solve(raise_error=False)
    if sol.info.status!='solved':return (0.,0.),False
    v,w=np.clip(sol.x[:2],[0,-1.2],[.8,1.2])
    return (v,w),bool(np.all(a*v-b>=-1e-4) and np.max(sol.x[2:-1])<=1e-4)

def sweep(p,seq,c,r,dt):
    # Bound arc deviation from each chord by max acceleration * dt^2 / 8.
    xy=path(p,seq,dt)
    start=np.broadcast_to(p.position,(*xy.shape[:-2],1,2))
    rel=np.concatenate((start,xy),axis=-2)[...,None,:,:]-c
    x=rel[...,:-1,:]
    d=np.diff(rel,axis=-2)
    t=np.clip(-(x*d).sum(-1)/np.maximum(1e-16,(d*d).sum(-1)),0,1)
    err=np.abs(seq[...,0]*seq[...,1])*dt**2/8
    return (norm(x+t[...,None]*d)-.25-np.maximum(r[:,1:],r[:,:-1])-err[...,None,:]).min(axis=(-1,-2))

def validate(p,a,c,r,visible):
    if abs(a[0])*.2+a[0]**2/2+.18>visible:return 'V'
    seq=np.tile(a,(20,1))
    if sweep(p,seq,c,r,.05)<=0:return 'R'
    backups=np.tile(np.array([[0.,0.],[.1,.6],[.1,-.6]])[:,None,:],(1,20,1))
    backups[:,:2]=a
    backups[0,2:,0]=np.maximum(0,a[0]-.05*np.arange(1,19))
    if sweep(p,backups,c,r,.05).max()<.02:return 'B'
    return 'pass'

def emergency(p,c,r,visible):
    # Restrict the template set to braking, yielding and stationary hold.
    for a in [(min(.16,p.v),0.),(.1,.6),(.1,-.6)]:
        if a[0]<=0 or a[0]*.2+a[0]**2/2+.18>visible:continue
        if a[1]==0 and p.v<=a[0]:continue
        if sweep(p,np.tile(a,(10,1)),c[:,::2],r[:,::2],.1)<.02:continue
        if a[1]==0 and (norm(path(p,np.array([a]),.1)[0]-c[:,2])-r[:,2]).min()<(norm(p.position-c[:,0])-r[:,0]).min():continue
        return a
    return (0.,0.)

def episode(scene,seed,mode,writer):
    sc=make_scenario(scene if scene!='dynamic_blocking' else 'single_crossing',seed)
    obs=np.random.default_rng(seed)
    rng=np.random.default_rng(seed+1)
    p=sc.initial_robot
    pos=np.array([e.position for e in sc.entities])
    vel=np.array([e.velocity for e in sc.entities])
    radius=np.array([e.radius for e in sc.entities])
    if scene=='dynamic_blocking':
        pos[0]=[3.,-1.4]
        vel[0]=[0,.48]
    conf=np.array([e.confidence for e in sc.entities])
    kf=ConstantVelocityKalman(.0001,.0004)
    policy=GoalFollowingVLNPolicy(.8,1.2)
    tracks=np.column_stack([pos,vel])
    covs=np.tile(np.eye(4)*.001,(len(pos),1,1))
    n_em=n_miss=hit=done=0
    side=1 if seed%2 else -1
    for i in range(120):
        t0=time.perf_counter()
        if scene=='dynamic_blocking':vel[0,1]=0 if 29<=i<55 else .48
        for j,z in enumerate(pos+obs.normal(0,.02,pos.shape)):
            pred=kf.predict(tracks[j],covs[j],.1) if i else (tracks[j],covs[j])
            tracks[j],covs[j]=kf.update(*pred,z)
        c,r,plan=tubes(tracks,covs,radius,conf)
        intent=policy.propose(p,sc.goal)
        a=(intent.v,intent.omega)
        reason=route='direct'
        ms=lambda:(time.perf_counter()-t0)*1000
        if mode!='direct':
            g=Gateway(i,i)
            nom=choose(p,sc.goal,intent,c,r if mode=='coupled' else plan,rng,side)
            a,z=repair(p,nom,tracks,r,sc.goal)
            reason=validate(p,a,c,r,3.) if z else 'Z/QP'
            ticket=g.issue(a,'FullCert',ms(),reason=='pass')
            if not ticket:
                g.revoked=True
                a=emergency(p,c,r,3.) if ms()<=100 else (0.,0.)
                ticket=g.issue(a,'EmergencyCert',ms(),True)
            if g.commit(ticket,a,ms())!='accepted':
                n_miss+=1
                route='no_write'
                a=(0.,0.)
            else:
                route=ticket.route
                n_em+=route=='EmergencyCert'
        elapsed=ms()
        v,w=a
        nxt=pos+.1*vel
        gap=sweep(p,np.array([a]),np.stack((pos,nxt),1),np.repeat(radius[:,None],2,axis=1),.1)
        xy=path(p,np.array([a]),.1)[0]
        p=RobotState(*xy,p.theta+.1*w,v,w)
        pos=nxt
        hit=int(gap<=0)
        done=int(norm(xy-sc.goal)<=.3 and not hit)
        writer.writerow([scene,seed,mode,i,*xy,v,w,reason,route,round(elapsed,4),gap])
        if hit or done:break
    return [scene,seed,mode,i+1,done,hit,n_em,n_miss,1-norm(xy-sc.goal)/6]

def run():
    rows=[['scene','seed','mode','steps','reached','contact','emergency','no_write','progress']]
    with (OUT/'digital_steps.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['scene','seed','mode','step','x','y','v','omega','check','route','ms','gap'])
        for scene in ['dense_crossing','narrow_corridor','dynamic_blocking']:
            for seed,*_ in blocks():
                for mode in ('direct','coupled','split'):
                    rows.append(episode(scene,seed,mode,writer))
            print(scene,len(rows)-1,flush=True)
    save('digital_episodes',rows)
    assert len(rows)==271
if __name__=='__main__':run()

def choose_weighted(p,goal,intent,c,r,rng,side,weight):
    u=rng.normal([intent.v,intent.omega],[.22,.45],(50,10,2))
    u[:15,:,1]+=0.55*side
    u[15:25,:,1]-=0.55*side
    u[25:30,:,0]*=.15
    u=np.clip(u,[0,-1.2],[.8,1.2])
    xy=path(p,u,.1)
    gap=(norm(xy[:,None]-c[None,:,2::2])-.25-r[None,:,2::2]).min(axis=1)
    cost=norm(xy[:,-1]-goal)**2+6*(np.maximum(.2-gap,0)**2).sum(axis=1)
    cost+=weight*.15*np.exp(-4*np.maximum(gap,0)).sum(axis=1)+.05*(np.diff(u,axis=1)**2).sum(axis=(1,2))
    cost+=.2*(np.maximum(-side*xy[:,:,1],0)**2).sum(axis=1)+.03*(u[:,:,0]<.05).sum(axis=1)
    w=np.exp(cost.min()-cost)
    return np.average(u[:,0,:],weights=w,axis=0)
