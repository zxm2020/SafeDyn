"""Single publisher with a bounded worker slot. Simulation only; no device calls."""
from pathlib import Path
import sys,os,inspect,textwrap,time,math,threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from src.common import ROOT
OUT = ROOT / "results" / "deadline"
(OUT / "data").mkdir(parents=True, exist_ok=True)
from experiments.deadline import synchronous as V
from experiments.shared import world,E,G,D,Gateway,T,RobotState,seeds,norm,update,brake,np,replace
# Keep the original QP, all predicates and recovery. Workers cannot write or issue tickets.
code=textwrap.dedent(inspect.getsource(G.Pilot.commit)).split('    ticket=g.issue')[0]
code=replace(code,'def commit(','def regular(')
code+='\n    return tuple(a),why=="pass",primary\n'
exec(code,dict(vars(G)),ns:={})
regular=ns['regular']
BUDGET=85_000_000; DEADLINE=100_000_000
def worker(pilot,p,goal,nom,tr,c,r,vis,i,t0,injection):
    result=regular(pilot,p,goal,nom,tr,c,r,vis,i,t0)
    finish=T()
    if injection:time.sleep(injection*.001)
    return (*result,finish,T())
def emergency(p,c,r,vis):
    # At t=0 all commands share the same pose. Below the original .02 margin none can pass.
    d0=(norm(p.position-c[:,0])-.25-r[:,0]).min()
    if d0<.02:return None,'initial_gap'
    options=[(.1,.6),(.1,-.6),(0.,0.)]
    speed=min(.16,max(0,p.v))
    if speed>0 and speed<p.v:
        a=(speed,0.)
        if (norm(update(p,a).position-c[:,2])-.25-r[:,2]).min()>=d0:options.insert(0,a)
    opts=np.array([a for a in options if brake(a[0])<=vis],float)
    if not len(opts):return None,'visibility'
    gaps=D.sweep(p,np.repeat(opts[:,None,:],10,axis=1),c[:,::2],r[:,::2],.1)
    ok=np.flatnonzero(gaps>=.02)
    return (tuple(opts[ok[0]]),'ok') if len(ok) else (None,'no_prefix')
class Manager:
    def __init__(self,pool,prevent=False):
        self.pool=pool;self.prev=None;self.pilot=G.Pilot()
        self.prevent=prevent;self.away=None;self.ttl=0
    def precursor(self,p,tr,c,r,vis,nom):
        # Forecast loss of a safe stationary fallback in the control frame. No ground-truth input.
        delta=tr[:,:2]-p.position
        direction=np.array([math.cos(p.theta),math.sin(p.theta)])
        closing=-(delta*tr[:,2:]).sum(1)/np.maximum(norm(delta),1e-6)
        if self.ttl:
            self.ttl-=1
            j=self.j
            if abs((p.position-tr[j,:2])@self.normal)<1.06 and (delta[j]@self.axis)>-.30:
                err=G.wrap(self.away-p.theta)
                return (min(.50,G.cap(vis)) * max(0.,math.cos(err))**2,float(np.clip(3*err,-1.2,1.2))),True
            self.ttl=0
        speed=norm(tr[:,2:])
        forward=delta@direction
        # Head-on encounters only. Use a 3 s fallback reserve, not an extension of the authorisation horizon.
        dt=np.clip(-(delta*tr[:,2:]).sum(1)/np.maximum(1e-6,speed**2),0,3.)
        miss=norm(delta+dt[:,None]*tr[:,2:])
        risk=(closing>.105)&(closing>.78*speed)&(forward>1.)&((tr[:,2:]@direction)<-.60*speed)&(miss<(.25+r[:,-1]+.45))&(norm(delta)<3.2)
        if risk.any():
            self.j=j=int(np.argmin(np.where(risk,miss,1e9)))
            axis=-tr[j,2:]/speed[j]
            normal=np.array([-axis[1],axis[0]])
            if delta[j]@normal>0:normal=-normal
            self.axis=axis;self.normal=normal
            self.away=math.atan2(normal[1],normal[0])
            self.ttl=42
            err=G.wrap(self.away-p.theta)
            return (min(.50,G.cap(vis))*max(0.,math.cos(err))**2,float(np.clip(3*err,-1.2,1.2))),True
        return nom,False
    def tick(self,p,goal,nom,tr,c,r,vis,i,t0,force='',injection=0):
        g=Gateway(i,i);triggered=False
        cert=esc=decision=enter=validated=write=0
        why=force;miss='none';a=None;route='no_write';future=None
        if not force and self.prevent:
            nom,triggered=self.precursor(p,tr,c,r,vis,nom)
        if not force:
            if self.prev is not None and not self.prev.done():
                why='busy'
            elif T()-t0>=BUDGET:why='budget'
            else:
                future=self.pool.submit(worker,self.pilot,p,goal,nom,tr,c,r,vis,i,t0,injection)
                self.prev=future
                try:
                    trial,good,why,completed,offered=future.result(timeout=max(0,(t0+BUDGET-T())/1e9))
                    cert=T()
                    if cert-t0>BUDGET:why='budget'
                    elif good:a=trial
                except TimeoutError:why='budget'
        def issue(a,kind):
            return g.issue(a,kind,(T()-t0)*1e-6,True)
        ticket=issue(a,'FullCert') if a is not None else None
        if not ticket:
            esc=T();g.revoked=True
            a,miss=emergency(p,c,r,vis)
            decision=T()
            if a is not None:ticket=issue(a,'EmergencyCert')
        if ticket is not None:
            enter=T()
            # Standard tick, pose, config, digest, revocation, expiry and single-use checks.
            if g.commit(ticket,a,(T()-t0)*1e-6)=='accepted':
                validated=T()
                # The externally visible slot is the last operation, after rechecking expiry.
                if validated-t0<DEADLINE-100_000:
                    self.slot=(i,tuple(a),ticket.route)
                    write=T();route=ticket.route
                else:miss='expired'
            else:miss='gate'
        elif a is not None:miss='expired'
        if not write:a=(0.,0.)
        return tuple(a),route,why,miss,[cert,esc,decision,enter,validated,write],int(triggered),future
