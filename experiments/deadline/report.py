from experiments.deadline.authorization import *
import pandas as pd,json,hashlib
R=OUT/'tables';R.mkdir(exist_ok=True)
def read(k):return pd.read_csv(OUT/'data'/(k+'.csv.gz'))
def save(k,rows):
    d=pd.DataFrame(rows)
    d.to_csv(R/(k+'.csv'),index=False,encoding='utf-8-sig')
    print(k,len(d))
def augment(q):
    q=q.copy()
    q['wrote']=q.write.gt(0)
    q['denied']=~q.wrote
    q['late']=q.wrote & ((q.write-q.t0)>DEADLINE)
    q['ontime']=q.wrote&~q.late
    q['moving']=((q.v.abs()>.001)|(q.w.abs()>.001))&q.ontime
    q['forward']=(q.v>.03)&q.ontime
    q['proc_over']=(q.end-q.t0)>DEADLINE
    q['em']=q.wrote&(q.esc>0)
    assert not (q.denied & ((q.v.abs()>.001)|(q.w.abs()>.001))).any()
    assert not (q.wrote & ((q.write<q.t0)|(q.write>q.end))).any()
    q['work_ms']=(q.end-q.t0)/1e6
    q['write_ms']=((q.write-q.t0)/1e6).where(q.wrote)
    q['decision_ms']=((q.decision-q.esc)/1e6).where(q.em)
    q['em_ms']=((q.write-q.esc)/1e6).where(q.em)
    assert ((q.loc[q.em, 'esc'] <= q.loc[q.em, 'decision']) & (q.loc[q.em, 'decision'] <= q.loc[q.em, 'write'])).all()
    q['post_decision_ms']=((q.write-q.decision)/1e6).where(q.em)
    q['response_ms']=((q.write-q.schedule)/1e6).where(q.wrote)
    q['jitter_ms']=(q.t0-q.schedule)/1e6
    return q
def timing(q):
    r=dict(ticks=len(q),on_time=q.ontime.sum(),on_rate=q.ontime.mean(),not_written=q.denied.sum(),late=q.late.sum(),motion=q.moving.sum(),motion_rate=q.moving.mean(),forward=q.forward.sum(),work_over=q.proc_over.sum(),full=(q.path=='FullCert').sum(),escalations=(q.esc>0).sum(),emergency=q.em.sum(),busy=(q.reason=='busy').sum())
    assert r['on_time']+r['not_written']+r['late']==len(q)
    for col in ['work_ms','write_ms','decision_ms','em_ms','post_decision_ms','response_ms','jitter_ms']:
        v=q[col].dropna()
        r.update({col+'_p99':v.quantile(.99),col+'_max':v.max(),col+'_mean':v.mean()})
    return r
def summary(q):
    z=q.groupby(['seed','family','level'])
    e=q[q.tick==199]
    assert len(e)==len(z)
    safe=e.set_index(['seed','family','level']).goal_dist.le(.30)
    safe_contact=safe & (z.clearance.min()>.30)
    safe_window=safe & (z.unsafe.sum()==0)
    return dict(**timing(q),safe_contact=int(safe_contact.sum()),safe_window=int(safe_window.sum()),episodes=len(e),reached=(e.goal_dist<=.30).sum(),end_distance=e.goal_dist.mean(),unsafe=q.unsafe.sum(),risk=q.unsafe.mean(),contact=(z.clearance.min()<=.30).sum(),overlap=(z.clearance.min()<=.49).sum(),prevent=q.preventive.sum())
def early():
    d=pd.concat([read('delay'),read('same_delay')],ignore_index=True)
    assert len(d)==17280 and not d.duplicated(['arm','seed','level','inject','tick']).any()
    d=augment(d)
    save('delay',[dict(arm=a,inject=i,**timing(q)) for (a,i),q in d.groupby(['arm','inject'])])
    save('loads',[dict(arm=a,inject=i,level=l,**timing(q)) for (a,i,l),q in d.groupby(['arm','inject','level'])])
    r=read('revoke')
    assert len(r)==5040
    r['phase']=np.where(r.arrival<85,'before85',np.where(r.arrival<=100,'85to100','after100'))
    save('revocation',[dict(phase=p,revoke=m,attempts=len(q),accepted=(q.outcome=='accepted').sum(),revoked=(q.outcome=='revoked').sum(),expired=(q.outcome=='expired').sum()) for (p,m),q in r.groupby(['phase','revoke'])])
def main():
    rows=[];by=[];detail=[];pairs=[];margins=[]
    for tag in ['original','fresh','pressure']:
        a=read(tag) if tag=='pressure' else pd.concat([read(tag),read('same_'+tag)],ignore_index=True)
        a=augment(a)
        n={'original':30,'pressure':40,'fresh':10}[tag]
        assert len(a)==n*18*200*(1 if tag=='pressure' else 4)
        assert a.groupby(['arm','seed','family','level']).tick.nunique().eq(200).all()
        for arm,q in a.groupby('arm'):
            rows.append(dict(cohort=tag,arm=arm,**summary(q)))
            for f,z in q.groupby('family'):
                by.append(dict(cohort=tag,arm=arm,family=f,**summary(z)))
                for l,u in z.groupby('level'):
                    detail.append(dict(cohort=tag,arm=arm,family=f,level=l,**summary(u)))
            for miss,z in q[q.denied].groupby('miss'):
                margins.append(dict(cohort=tag,arm=arm,reason=miss,n=len(z)))
        if tag!='pressure':
            a['near']=a.clearance<=.30
            a['overlap']=a.clearance<=.49
            a['end_dist']=a.goal_dist.where(a.tick==199)
            a['reached']=a.end_dist.le(.30).where(a.tick==199).astype(float)
            e=a.groupby(['arm','seed','family','level']).agg(dict(ontime='mean',moving='mean',forward='mean',unsafe='mean',work_ms='mean',near='max',overlap='max',end_dist='mean',reached='mean')).astype(float)
            e['safe_contact']=e.reached*(1-e.near)
            e['safe_window']=e.reached*(e.unsafe==0)
            for x,y in [('Reserve','Synchronous'),('Clock','Synchronous'),('Reserve','Clock'),('Async','Synchronous'),('Clock','Async')]:
                assert e.loc[x].index.equals(e.loc[y].index)
                delta=(e.loc[x]-e.loc[y]).groupby('seed').mean()
                assert len(delta)==n
                boot=np.random.default_rng(20261223).integers(n,size=(10000,n))
                for metric,diff in delta.items():
                    lo,hi=np.quantile(diff.values[boot].mean(1),[.025,.975])
                    pairs.append(dict(cohort=tag,first=x,second=y,metric=metric,seeds=n,delta=diff.mean(),lo=lo,hi=hi))
    save('main',rows);save('family',by);save('detail',detail);save('paired',pairs);save('miss',margins)
if __name__=='__main__':
    early()
    if 'early' not in sys.argv:main()
