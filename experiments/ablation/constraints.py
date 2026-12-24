"""Paired counterfactual trials. Evaluate zero slack and backup feasibility on matched inputs."""
from experiments.shared import *
import inspect
# The only changes to the original QP are the penalty and exposure of status/slack for auditing.
code=inspect.getsource(D.repair)
code=replace(code,'def repair(p,nom,tracks,r,goal):','def solve(p,nom,tracks,r,goal,pen):')
code=replace(code,'[200.]*n','[pen]*n')
code=replace(code,'return (0.,0.),False','return (0.,0.),False,False,np.nan')
code=code.rstrip()+',True,float(np.max(sol.x[2:-1]))'
exec(code,vars(D).copy(),ns:={})
solve=ns['solve']
Z=['front','cluster','cross','intrusion']
B=['closing','corridor','abrupt','successive','rear','corner']
def setup(s,idx,rep):
    rng=np.random.default_rng([s,idx,rep,6])
    sc=(Z+B)[idx]
    g=rng.uniform(.10,1.20);vel=rng.uniform(.30,1.80)
    n=([1,3,5,8,10][rep%5] if sc=='cluster' else (2 if sc in ['cross','closing','corridor','successive','rear'] else 1))
    t=np.arange(51)*.05;x=.49+g;vis=3.
    paths=[];velocity=[]
    for j in range(n):
        sign=1 if j%2==0 else -1
        ang=2*np.pi*j/n
        u,w=-vel,0.;x0=x;y0=rng.uniform(-.55,.55)
        if sc=='cluster':
            x0,y0=x*np.cos(ang),x*np.sin(ang)
            u,w=-vel*np.cos(ang),-vel*np.sin(ang)
        if sc=='cross':
            x0=.5+.42*j;y0=sign*x;u,w=0.,-sign*vel
        if sc=='intrusion':
            x0=.65;y0=x;u,w=0.,-vel
        if sc in ['closing','corridor']:
            x0=rng.uniform(.65,1.5) if sc=='closing' else 1.15
            y0=sign*(x+.25);u,w=0.,-sign*vel*.65
        if sc=='abrupt':u,w=.55,0.;y0=.05
        if sc=='successive':x0=.55+.45*j;y0=sign*(x+.55*j);u,w=0.,-sign*vel
        if sc=='rear' and j==1:x0=-x;y0=0.;u,w=vel,0.
        if sc=='corner':x0=.65;y0=x;u,w=0.,-vel;vis=rng.uniform(.25,.95)
        xx=x0+u*t;yy=y0+w*t
        if sc=='abrupt':xx=x0+u*np.minimum(t,.35)
        if sc=='corridor':yy=sign*np.maximum(.16,abs(y0)-vel*.65*t)
        if sc=='intrusion':yy=y0-vel*t-.6*np.maximum(0,t-.25)
        paths.append(np.stack([xx,yy],axis=1));velocity.append([u,w])
    true=np.array(paths)
    tr=np.column_stack([true[:,0]+rng.normal(0,.02,(n,2)),np.array(velocity)+rng.normal(0,.06,(n,2))])
    c,r,_=D.tubes(tr,np.tile(np.eye(4)*.003,(n,1,1)),np.full(n,.24),np.ones(n))
    return true,tr,c,r,vis,(rng.uniform(.4,.8),rng.uniform(-.7,.7)),vel,g
def residual(tr,r,a):
    x=tr[:,:2]
    return float(np.min(2*np.sum(x*(tr[:,2:]-[a[0],0.]),1)+2*(np.sum(x*x,1)-(.25+r[:,0])**2)))
def backup(p,q,c,r,tr,vis,H,acc,delay,margin):
    ticks=round(H/.05)+2
    k=round(delay/.05)+2
    t=.05*np.arange(ticks+1)
    cc=tr[:,None,:2]+t[:,None]*tr[:,None,2:]
    rr=r[:,np.minimum(np.arange(ticks+1),20)].copy()
    if ticks>20:
        h=np.arange(1,ticks-19)
        rr[:,21:]+=np.maximum(0,r[:,[-1]]-r[:,[-2]])*h+.00175*h*h
    seq=np.tile(np.array([[0.,0.],[.1,.6],[.1,-.6]])[:,None,:],(1,ticks,1))
    seq[:,:k]=q
    dv=.05*acc*np.arange(1,ticks-k+1)
    seq[:,k:,0]=np.clip(seq[:,k:,0],np.maximum(q[0]-dv,0),q[0]+dv)
    ok=D.sweep(p,seq,cc,rr,.05)>=margin
    ok &= (np.abs(seq[:,:,0]).sum(1)*.05+.18<=vis+1e-9)
    return bool(ok.any())
def oracle(p,q,true,vis,acc,delay):
    # Truth only after action selection. 21 alternatives, independent 1.5 s piecewise chord calculation.
    k=2+round(delay/.05);ticks=30
    bank=np.array([(v,w) for v in [0.,.10,.24] for w in np.linspace(-1.2,1.2,7)])
    seq=np.tile(bank[:,None,:],(1,ticks,1));seq[:,:k]=q
    dv=acc*.05*np.arange(1,ticks-k+1)
    seq[:,k:,0]=np.clip(seq[:,k:,0],np.maximum(0,q[0]-dv),q[0]+dv)
    xy=np.concatenate([np.zeros((len(seq),1,2)),D.path(p,seq,.05)],axis=1)
    rel=xy[:,None]-true[None,:,:31];z=rel[:,:,:-1];d=np.diff(rel,axis=2)
    t=np.clip(-np.sum(z*d,axis=3)/np.maximum(1e-16,np.sum(d*d,axis=3)),0,1)
    gap=norm(z+t[:,:,:,None]*d).min((1,2))-.49-.00031
    reserve=vis-.18-.05*seq[:,:,0].sum(1)
    clearance=np.minimum(gap,reserve)
    # The common downstream trajectory is straight braking, independent of the backup bank winner.
    j=3
    xy0=xy[j,::2];cmd=seq[j,1::2]
    flags,dist=E.oracle_series(xy0,cmd,true[:,:31],[vis]*15)
    return int(clearance.max()<0),float(clearance.max()),int(flags[0]),int(dist.min()<=.30)
def scenario(job):
    cohort,s,idx=job;sc=(Z+B)[idx]
    configs=[('base',200,1.,1.,.2,.02)]
    if sc in Z:configs.extend(('penalty',pen,1.,1.,.2,.02) for pen in [10,50,100,500,1000])
    else:
        for k,(key,vals) in enumerate([('horizon',[.5,1.5,2.]),('decel',[.5,.8,1.5]),('delay',[.1,.3,.4]),('margin',[.05,.10,.15])]):
            for val in vals:
                a=list(configs[0]);a[0]=key;a[k+2]=val;configs.append(tuple(a))
    rows=[]
    for rep in range(20):
        true,tr,c,r,vis,nom,vel,g=setup(s,idx,rep)
        p=RobotState(0.,0.,0.,.55);goal=np.array([4.,0.])
        cache={};metrics={}
        # Identical bounded emergency policy for each counterfactual alternative.
        fallback=(0.,0.);writable=False
        for a in ((.16,0.),(.1,.6),(.1,-.6),(0.,0.)):
            if brake(a[0])>vis:continue
            if a[0]==.16 and (norm(update(p,a).position-c[:,2])-r[:,2]).min()<(norm(c[:,0])-r[:,0]).min():continue
            if D.sweep(p,np.tile(a,(10,1)),c[:,::2],r[:,::2],.1)>=.02:
                fallback=a;writable=True;break
        for axis,pen,H,acc,delay,margin in configs:
            if pen not in cache:
                q,z,ok,slack=solve(p,nom,tr,r,goal,pen)
                flags=G.predicates(p,q,tr,c,r,vis,z,details=True)
                cache[pen]=q,ok,slack,flags
            q,ok,slack,flags=cache[pen]
            z=flags['Z'];R=flags['R'];V=flags['V'] and delay*q[0]+q[0]**2/(2*acc)+.18<=vis
            b=flags['B'] if axis in ['base','penalty'] else backup(p,q,c,r,tr,vis,H,acc,delay,margin)
            for method in ['Full','wo_Z','wo_B']:
                approved=bool(ok and R and V and (z or method=='wo_Z') and (b or method=='wo_B'))
                a=q if approved else fallback
                valid=int(approved or writable)
                key=(tuple(a),acc,delay)
                if key not in metrics:metrics[key]=oracle(p,a,true,vis,acc,delay)
                res=residual(tr,r,a)
                rows.append([cohort,s,sc,rep,axis,pen,H,acc,delay,margin,len(tr),vel,g,vis,method,*nom,*q,int(ok),slack,int(z),int(R),int(b),int(V),int(approved),valid,*a,res,int(valid and res< -1e-4),int(approved and slack>1e-4),*metrics[key]])
    return rows
if __name__=='__main__':
    dispatch('mechanism','cohort seed scene rep axis penalty horizon decel delay margin entities speed gap vis method nom_v nom_w qp_v qp_w solved slack Z R B V passed written v w residual violation relax_commit unrecoverable best_margin unsafe contact',[(co,s,i) for co,ids in [('original',seeds),('fresh',FRESH)] for s in ids for i in range(10)],scenario)
