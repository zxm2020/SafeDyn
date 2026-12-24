from experiments.navigation.episodes import *
import pandas as pd
def forecast(job):
    seed,sc,stress,steps,idx,covered,allhit,g,alpha=job
    true,rad=world(sc,seed)
    trk=Tracker(true,seed)
    count=np.zeros(2,int);full=np.zeros(2,int);total=0;rs=np.zeros(2)
    for i in range(steps):
        tr,cov=trk.step(true,i,stress)
        conf=np.ones(len(tr))
        c,r,_=scaled(tr,cov,rad,conf,alpha)
        _,c2,r2,_=predict(tr,cov,rad,conf,alpha,i,stress,trk.missed)
        for j,(center,radius) in enumerate(((c,r),(c2,r2))):
            hits=norm(center[:,1:]-true[:,2*i+1:2*i+21])<=radius[:,1:]-rad[:,None]
            count[j]+=hits.sum();full[j]+=hits.all();rs[j]+=radius[:,1:].sum()
        total+=hits.size
    assert count[0]==covered and full[0]==allhit
    return [[g,seed,sc,stress,idx,steps,alpha,total,*count,*full,rs[0]/total,rs[1]/total]]
if __name__=='__main__':
    frames=[]
    for file in ('coverage_cal','coverage_eval','tracking'):
        rows=pd.read_csv(ROOT/'results'/f'{file}.csv')
        # The confidence condition is pose-dependent. Use the complete closed-loop test for that condition.
        rows=rows[rows.stress!='confidence']
        frames.extend((r.seed,r.scene,r.stress,r.steps,r.idx,r.covered,r.joint,r.group,r.alpha) for r in rows.itertuples())
    dispatch(frames,'forecast',forecast,'group seed scene stress idx steps alpha cells old_hits new_hits old_joint new_joint old_rad new_rad'.split(),12)
    print('audited')
