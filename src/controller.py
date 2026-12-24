"""SafeDyn local controller, simulator only. Never receives ground truth or oracle flags."""
from src.engine import *
from src.digital import choose_weighted
from collections import Counter
GRID=np.arange(21)*.05
def predict(tr,cov,rad,conf,alpha,age,stress,miss):
    # Predict ahead from the time-stamped measurement if delivered late.
    dt=min(.15,.1*age) if stress=='delay' else 0.
    aligned=tr.copy()
    aligned[:,:2]+=dt*tr[:,2:]
    c,r,plan=scaled(aligned,cov,rad,conf,alpha)
    t=GRID[None,:]
    # Bounded speed uncertainty at initialization, extra uncertainty on dropouts.
    # Add an acceleration budget of 0.60 m/s^2 to the original forecast.
    cold=np.maximum(0.,.90/(1+age*.55)-np.sqrt(cov[:,2,2])*alpha)
    r+=cold[:,None]*t+(.30 if age<8 else .09)*(t+dt)**2+.08*miss[:,None]*t
    if stress=='noise':r+=.04*t
    assert (plan<=r).all()
    return aligned,c,r,plan

def predicates(p,a,tr,c,r,vis,solved=True,details=False,omit=''):
    # Re-evaluate the unrelaxed residual on the final action. No slack substitution.
    rel=p.position-tr[:,:2]
    h=np.sum(rel*rel,1)-(.25+r[:,0])**2
    vel=np.array([math.cos(p.theta),math.sin(p.theta)])*a[0]
    z=solved and np.all(2*np.sum(rel*(vel-tr[:,2:]),1)+2*h>=-1e-4)
    v=brake(a[0])<=vis
    if not details:
        if not z and omit!='Z':return 'Z'
        if not v and omit!='V':return 'V'
    R=sweep(p,np.tile(a,(20,1)),c,r,.05)>0
    if not details and not R and omit!='R':return 'R'
    # A full second after the committed tick, with a 0.20s response delay.
    # Extrapolate the same forecast by 0.10s, with nondecreasing radius.
    tail=np.array([.05,.10])
    cc=np.concatenate([c,c[:,[-1]]+tail[None,:,None]*tr[:,None,2:]],axis=1)
    dr=np.maximum(0,r[:,-1]-r[:,-2])
    rr=np.column_stack([r,r[:,-1]+dr+.002,r[:,-1]+2*dr+.007])
    b=np.tile(np.array([[0.,0.],[.1,.6],[.1,-.6]])[:,None,:],(1,22,1))
    b[:,:6]=a
    b[0,6:,0]=np.maximum(0.,a[0]-.05*np.arange(1,17))
    b[1:,6:,0]=np.clip(.1,np.maximum(0,a[0]-.05*np.arange(1,17)),a[0]+.05*np.arange(1,17))
    ok=sweep(p,b,cc,rr,.05)>=.02
    # Backup must fit in the measured free distance, not just pass a point test.
    if omit!='V':ok &= ((np.abs(b[:,:,0]).sum(1)*.05+.18)<=vis+1e-9)
    flags={'Z':bool(z),'V':bool(v),'R':bool(R),'B':bool(ok.any())}
    if details:return flags
    return next((k for k,val in flags.items() if not val and k!=omit),'pass')

def cap(vis):
    return min(.8,max(0.,math.sqrt(.04+2*max(0.,vis-.18))-.20001))
def wrap(x):return (x+math.pi)%(2*math.pi)-math.pi
class Pilot:
    def __init__(self):
        self.side=0;self.prev=0.;self.stuck=0;self.timer=0;self.target=None
        self.refuge=None;self.life=0
    def divert(self,p,goal,tr,env):
        # Look for a predicted collision course with approaching or crossing tracks.
        # Navigation mesh supplies free directions only. No scenario label or oracle.
        point=tr[:,:2]-p.position
        dist=norm(point)
        speed=norm(tr[:,2:])
        bearing=point/np.maximum(dist[:,None],1e-6)
        closing=-np.sum(bearing*tr[:,2:],axis=1)
        if self.life>0:
            self.life-=1
            j=self.threat
            if dist[j]<4.2 and closing[j]>-.12 and np.dot(point[j],self.axis)>-.4:
                if norm(self.refuge-p.position)<.18:return (0.,0.)
                aim=self.refuge-p.position
                angle=wrap(math.atan2(aim[1],aim[0])-p.theta)
                return .72*max(0.,math.cos(angle))**2,float(np.clip(3.4*angle,-1.2,1.2))
            self.life=0
        direct=goal-p.position
        direct=direct/max(1e-6,norm(direct))
        indices=np.where((dist<4.1)&(dist>1.1)&(closing>.115)&(closing>.72*speed)&((tr[:,2:]@direct)<-.55*speed)&((bearing@direct)>.58))[0]
        if not len(indices):return
        j=indices[dist[indices].argmin()]
        axis=-tr[j,2:]/max(speed[j],1e-6)
        lateral=np.array([-axis[1],axis[0]])
        choices=[]
        for side in (-1,1):
            for forward in (.06,.38,.70):
                ray=side*lateral+axis*forward
                ray=ray/norm(ray)
                th=math.atan2(ray[1],ray[0])
                length=min(1.55,env.visible(RobotState(p.x,p.y,th))-.23)
                if length<.58:continue
                goalpt=p.position+length*ray
                perp=abs((goalpt-tr[j,:2])@lateral)
                if perp<.64:continue
                crowd=norm(tr[:,:2]+2*tr[:,2:]-goalpt).min()
                score=min(perp,1.35)+.30*min(1.,crowd)-.17*abs(wrap(th-p.theta))
                choices.append((score,goalpt))
        if choices:
            self.refuge=max(choices,key=lambda x:x[0])[1]
            self.axis=axis;self.life=45;self.threat=j
            return self.divert(p,goal,tr,env)
    def steer(self,p,goal,nom,env,c,planning,vis):
        heading=math.atan2(*(goal-p.position)[::-1])
        err=wrap(heading-p.theta)
        if self.target is not None:
            turn=wrap(self.target-p.theta)
            if abs(turn)>.055 and vis<.32:
                return 0.,float(np.clip(4.*turn,-1.2,1.2))
            self.target=None
        # Scan directions in the local frame, no access to future dynamic positions.
        if vis<.44 or self.stuck>=3 or abs(err)>1.2:
            opts=[]
            for off in (0.,.15,-.15,.35,-.35,.72,-.72,1.3,-1.3,1.9,-1.9,2.6,-2.6,3.14):
                th=heading+off
                free=env.visible(RobotState(p.x,p.y,th))-.18
                face=wrap(th-p.theta)
                reach=min(.65,free)
                point=p.position+reach*np.array([math.cos(th),math.sin(th)])
                margin=float((norm(point-c[:,-1])-planning[:,-1]-.25).min())
                score=reach*math.cos(off)-.17*abs(off)-.035*abs(face)+.32*min(.20,margin)
                if self.timer>0 and self.side*face>0:score+=.035
                if free>.025:opts.append((score,face))
            turn=max(opts)[1] if opts else err
            self.timer=max(0,self.timer-1)
            if vis<.22 and opts:
                self.target=p.theta+turn
                return 0.,float(np.clip(4.*turn,-1.2,1.2))
            if abs(turn)>.15:
                if not self.timer:self.side=np.sign(turn);self.timer=6
                return (min(nom[0],cap(vis)) if abs(turn)<.53 else 0.,max(-1.2,min(1.2,2.6*turn)))
        return (min(nom[0],cap(vis)),max(-1.2,min(1.2,.68*nom[1]+.32*2*err)))
    def commit(self,p,goal,nom,tr,c,r,vis,i,t0,env=None,planning=None,omit='',recover=True):
        start=tuple(nom)
        if env is not None and recover:
            avoid=self.divert(p,goal,tr,env)
            if avoid is None or vis<.22:start=self.steer(p,goal,nom,env,c,planning,vis)
            else:start=(min(cap(vis),avoid[0]),avoid[1])
        elif recover and omit!='V':start=(min(nom[0],cap(vis)),nom[1])
        g=Gateway(i,i)
        ms=lambda:(T()-t0)/1e6
        # Avoid solving a soft QP for a requested pure turn with zero translational velocity.
        # The selected command is still checked against all original predicates.
        if abs(start[0])<1e-9:a,z=start,True
        else:a,z=repair(p,start,tr,r,goal)
        why=predicates(p,a,tr,c,r,vis,z,omit=omit)
        if recover:
            # Reject likely near-contact if this command were held for another half second.
            # Constant-velocity continuation from the observed track, no simulator truth.
            ext=np.arange(1,11)*.05
            cc=np.concatenate([c,c[:,[-1]]+ext[None,:,None]*tr[:,None,2:]],axis=1)
            rr=np.column_stack([r,r[:,[-1]]+ext[None,:]*.08])
            if why=='pass' and a[0]>.001 and sweep(p,np.tile(a,(30,1)),cc,rr,.05)<=0:why='lookahead'
        primary=why
        if why!='pass' and recover and ms()<70:
            # Each alternative obeys the same exact zero-slack, sweep, backup and visibility tests.
            # An analytic Z evaluation on the actual command replaces any reliance on QP slack.
            candidates=(min(.40,.74*start[0]),min(.18,.45*start[0]),min(.08,.25*start[0]),0.)
            for speed in candidates:
                q=(speed,start[1])
                if speed>0:
                    held=np.tile(q,(30,1))
                    if sweep(p,held,cc,rr,.05)<=0:
                        # R and B are evaluated unchanged below. Beyond the published horizon,
                        # require a safe braking forecast and reject oncoming head-on conflicts.
                        heading=np.array([math.cos(p.theta),math.sin(p.theta)])
                        delta=tr[:,:2]-p.position
                        oncoming=((tr[:,2:]@heading<-.10)&(delta@heading>0)&(norm(delta)<3.))
                        if oncoming.any():continue
                        held[6:,0]=np.maximum(0.,speed-.05*np.arange(1,25))
                        held[6:,1]=0.
                        if sweep(p,held,cc,rr,.05)<=0:continue
                if predicates(p,q,tr,c,r,vis,omit=omit)=='pass':
                    a=q;why='pass';break
        ticket=g.issue(a,'FullCert',ms(),why=='pass')
        if not ticket:
            g.revoked=True
            # No blind backward movement. A stationary stop with no safe prefix is a separate failure.
            candidates=[(min(.16,max(0,p.v)),0.),(.1,.6),(.1,-.6)]
            if env is not None:
                candidates.extend([(0.,.45*np.sign(start[1])),(-.08,0.)])
            candidates.append((0.,0.))
            a=(0.,0.);valid=False
            dist0=(norm(p.position-c[:,0])-.25-r[:,0]).min()
            for q in candidates:
                if ms()>98:break
                if q[0]<0:
                    if vis>=.35:continue
                    view=env.visible(RobotState(p.x,p.y,p.theta+math.pi))
                else:view=vis
                if brake(q[0])>view:continue
                if q[0]>0 and q[1]==0 and (q[0]>=p.v or (norm(update(p,q).position-c[:,2])-.25-r[:,2]).min()<dist0):continue
                if q[0]==0 and q[1]!=0 and env.visible(RobotState(p.x,p.y,p.theta+q[1]))<=vis+.001:continue
                if sweep(p,np.tile(q,(10,1)),c[:,::2],r[:,::2],.1)>=.02:
                    a=q;valid=True;break
            ticket=g.issue(a,'EmergencyCert',ms(),valid)
            if not valid:return (0.,0.),primary,'unverified_stop',None
        ok=g.commit(ticket,a,ms())=='accepted'
        return (a if ok else (0.,0.)),primary,(ticket.route if ok else 'no_write'),None
