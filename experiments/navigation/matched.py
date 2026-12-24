"""Paired fixed-candidate replay. Each base case supplies all five sources."""
from experiments.navigation.baselines import *
from experiments.navigation.supplement import propagate, action
def compare(job):
    s,sc,b,i=job
    rng=np.random.default_rng(s+cases.index(sc)*100+b)
    base,rad=world(sc,s)
    results=[]
    for point in range(2):
        offset=b*3+point*6
        truth=base[:,offset*2:offset*2+61]
        p=RobotState(.055*offset,0,0,.55)
        tr=np.column_stack((truth[:,0]+rng.normal(0,.03,(len(rad),2)),(base[:,offset*2+1]-base[:,offset*2])/.05+rng.normal(0,.06,(len(rad),2))))
        c,r,plan=tubes(tr,np.tile(np.eye(4)*.003,(len(rad),1,1)),rad,np.ones(len(rad)))
        goal=np.array([5.,0.])
        intent=GoalFollowingVLNPolicy(.8,1.2).propose(p,goal)
        raw=action(etp[i])
        level=(s+b+point)%3
        if rng.random()<[.10,.25,.50][level]:raw=(.8,0.)
        vln=type(intent)(*raw)
        forecast=[8,5,3][level]
        # Last sampled entity position held after the short planning horizon.
        short=c.copy();short[:,2*forecast:]=c[:,2*forecast:2*forecast+1]
        delay=[.15,.30,.60][level]
        stale=c-delay*tr[:,None,2:]
        bias=[.1,.25,.5][level]
        side=1 if tr[0,1]-delay*tr[0,3]+bias<0 else -1
        alts=[raw,choose(p,goal,vln,short,plan,rng,1),choose(p,goal,vln,stale,plan,rng,1),choose(p,goal,vln,c,plan*[.8,.6,.4][level],rng,-1),(.1,.6*side)]
        vis=[.55,.4,.26][level] if sc in ('sudden','occluded') else 3.
        for src,a in enumerate(alts):
            u=independent(p,a,truth[:,:31],vis)
            for m in methods+['Exempt'] if u else ['Direct']:
                if not u:results.append(['matched',s,sc,src,b,point,m,*a,0,None,None,None,None,None,None]);continue
                v,reason,route,_=decide('Direct' if m=='Exempt' else m,p,a,tr,c,r,goal,vis,0,T())
                q=p;commands=[];points=[p.position]
                for k in range(15):
                    if k==0:cmd=v
                    else:
                        # After the single-source exemption the common downstream guard resumes.
                        target=GoalFollowingVLNPolicy(.8,1.2).propose(q,goal)
                        new=(target.v,target.omega)
                        projected=tr.copy()
                        projected[:,:2]+=k*.1*tr[:,2:]
                        cc=c+k*.1*tr[:,None,2:]
                        cmd=decide('SafeDyn' if m=='Exempt' else m,q,new,projected,cc,r,goal,vis,k,T())[0]
                    q=update(q,cmd)
                    points.append(q.position);commands.append(cmd)
                actual=int(oracle_series(points,commands,truth,[vis]*15)[0][0])
                results.append(['matched',s,sc,src,b,point,m,*a,1,*v,int(np.allclose(v,a,atol=1e-5,rtol=0)),actual,reason,route])
    return results
if __name__=='__main__':
    dispatch([(s,sc,b,(a*50+j*5+b)%160) for a,s in enumerate(seeds) for j,sc in enumerate(cases) for b in range(5)],'paired',compare,fixed_header,20)
