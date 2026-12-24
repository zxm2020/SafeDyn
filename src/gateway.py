"""Offline execution contract model. No device interface. Time relative to tick start, ms."""
from src.common import save
from dataclasses import dataclass,replace
import hashlib,struct

def digest(a):
    return hashlib.sha256(struct.pack('!dd',*a)).hexdigest()

@dataclass(frozen=True)
class Ticket:
    tick:int
    pose:int
    config:str
    action:str
    route:str
    issue:float

class Gateway:
    def __init__(self,tick,pose,config='ch5'):
        self.tick,self.pose,self.config=tick,pose,config
        self.issued=None
        self.revoked=False
        self.used=False
        self.commits=[]

    def issue(self,action,route,ms,passed):
        if self.used or not passed or not 0<=ms<=100: return None
        if route=='FullCert':
            if self.revoked or ms>85:return None
        elif route=='EmergencyCert':
            self.revoked=True
        else:return None
        self.issued=Ticket(self.tick,self.pose,self.config,digest(action),route,ms)
        return self.issued

    def commit(self,t,a,ms):
        if t is None:return 'missing'
        if self.used:return 'replay'
        if not t.issue<=ms<=100 or t.tick!=self.tick:return 'expired'
        if t.action!=digest(a):return 'action'
        if t.pose!=self.pose:return 'pose'
        if t.config!=self.config or t!=self.issued:return 'config'
        if t.route=='FullCert' and self.revoked:return 'revoked'
        self.used=True
        self.commits.append(a)
        return 'accepted'

def run():
    rows=[['case','attempts','rejected','accepted','incorrect']]
    for case in ('missing','expired','replay','action','pose','config','accepted'):
        ok=wrong=0
        for i in range(2400):
            a=[(.3+i/10000,.1),(.1,.6),(0.,0.)][i%3]
            g=Gateway(i,i*2)
            t=g.issue(a,'EmergencyCert' if i%3 else 'FullCert',60,True)
            ms=95
            if case=='missing':t=None
            if case=='expired':ms=101
            if case=='replay':assert g.commit(t,a,80)=='accepted'
            if case=='action':a=(a[0]+.01,a[1])
            if case=='pose':g.pose+=1
            if case=='config':t=replace(t,config='old')
            start=len(g.commits)
            decision=g.commit(t,a,ms)
            ok+=len(g.commits)-start
            wrong+=decision!=case or len(g.commits)-start!=int(case=='accepted')
        rows.append([case,2400,2400-ok,ok,wrong])
    save('gateway',rows)
    assert not any(r[-1] for r in rows[1:])
    g=Gateway(1,1)
    assert not g.issue(a,'FullCert',85.01,True)
    t=g.issue(a,'FullCert',85,True)
    assert g.commit(t,a,100.01)=='expired' and g.commit(t,a,100)=='accepted'
    g=Gateway(2,2)
    t=g.issue(a,'FullCert',80,True)
    g.revoked=True
    assert g.commit(t,a,85)=='revoked' and not g.issue(a,'FullCert',85,True)
    assert not g.issue(a,'EmergencyCert',90,False)
    assert g.commit(g.issue(a,'EmergencyCert',90,True),a,100)=='accepted'
    print('Gateway model: 16800 decisions verified')
if __name__=='__main__':run()
