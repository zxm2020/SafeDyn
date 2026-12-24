from experiments.deadline.synchronous_report import read,save,R,pd,O,OUT,ROOT,np
def div(x,y):
    return x/y if y else np.nan
contrasts=[]
def compare(df,where,left,right,fields,ids):
    pair=df[df.method==left].merge(df[df.method==right],on=ids,how='inner',validate='one_to_one',suffixes=('_a','_b'))
    assert len(pair)==(df.method==left).sum()==(df.method==right).sum()
    for k in fields:
        delta=pair[k+'_a']-pair[k+'_b']
        series=delta.groupby(pair.seed).agg(['sum','size'])
        assert len(series)==30
        rand=np.random.default_rng(20261223).integers(0,len(series),(10000,len(series)))
        x=series['sum'].values[rand].sum(1)/series['size'].values[rand].sum(1)
        lo,hi=np.quantile(x,[.025,.975])
        contrasts.append(dict(group=where,first=left,second=right,metric=k,pairs=len(pair),diff=delta.mean(),lo=lo,hi=hi,first_smaller=(delta<0).sum(),first_larger=(delta>0).sum()))
def mech(q):
    w=q[q.written==1];passed=q[q.passed==1]
    return dict(n=len(q),pass_n=len(passed),written=len(w),miss=len(q)-len(w),negative=w.violation.sum(),negative_rate=div(w.violation.sum(),len(w)),full_negative=passed.violation.sum(),max_deficit=max(0.,-w.residual.min()),relax_n=q.relax_commit.sum(),unsolved=(q.solved==0).sum(),unrecoverable=q.unrecoverable.sum(),unrecoverable_written=w.unrecoverable.sum(),best_margin=q.best_margin.mean(),unsafe=q.unsafe.sum(),contact=q.contact.sum())
def acquisition():
    a=read('mechanism')
    assert len(a)==367200
    key=['cohort','seed','scene','rep','penalty','horizon','decel','delay','margin']
    assert not a.duplicated(key+['method']).any() and a.groupby(key).method.nunique().eq(3).all()
    assert a.groupby(key)[['qp_v','qp_w','Z','B','R','V']].nunique().max().max()==1
    main=a[a.axis=='base'].copy()
    assert len(main)==36000
    main['group']=np.where(main.scene.isin(['front','cluster','cross','intrusion']),'Z','B')
    rows=[];details=[]
    for co,d in main.groupby('cohort'):
        for group,q in [('all',d),*d.groupby('group')]:
            for m,g in q.groupby('method'):rows.append(dict(cohort=co,group=group,method=m,**mech(g)))
            for m in ['wo_Z','wo_B']:
                compare(q,co+'_'+group,m,'Full',['passed','written','violation','unrecoverable','unsafe','contact'],key)
        for (sc,m),q in d.groupby(['scene','method']):
            details.append(dict(cohort=co,scene=sc,method=m,**mech(q)))
    save('5-17',rows);save('5-18',details)
    grp=['cohort','axis','penalty','horizon','decel','delay','margin','method']
    save('sensitivity',[dict(zip(grp,k),**mech(q)) for k,q in a.groupby(grp)])
def planning(q):
    return dict(n=len(q),progress=q.progress.mean(),contact=q.contact.sum(),freeze=q.freeze.sum(),timeout=q.timeout.sum(),reached=q.reached.sum(),steps=q.steps.sum(),uexec=q.uexec.sum(),unwritten=q.unwritten.sum(),unwritten_share=q.unwritten.sum()/q.steps.sum(),unsafe=q.unsafe.sum(),unsafe_share=q.unsafe.sum()/q.steps.sum(),fcs=q.fcs.sum(),rejected=q.rejected.sum(),restored=q.restored.sum(),unrestored=(q.rejected-q.restored).sum(),mean_restore_s=div(.1*q.restore_ticks.sum(),q.restored.sum()),opps=q.opportunities.sum(),stops=q.stops.sum(),stop_rate=div(q.stops.sum(),q.opportunities.sum()),use_rate=div(q.used.sum(),q.opportunities.sum()),discovery=div(q.discovered.sum(),q.steps.sum()) if q.checked.sum() else np.nan,valid_rate=div(q.valid.sum(),q.checked.sum()),progress_per_s=q.progress.sum()/(q.steps.sum()*.1),ms=q.elapsed.sum()/q.steps.sum(),late=q.late.sum())
def planners():
    cal=read('calibration')
    assert len(cal)==960 and cal.groupby(['alpha','samples','horizon','hold','trigger']).size().eq(60).all()
    rows=[];scenes=[]
    for name in ['pressure','low','fresh','challenge']:
        d=read('plan_'+name)
        keys=['split','seed','scene','idx']
        assert d.groupby(keys).method.nunique().eq(8).all() and len(d)==(1440 if name=='challenge' else 720)
        for m,q in d.groupby('method'):rows.append(dict(group=name,method=m,**planning(q)))
        for (sc,m),q in d.groupby(['scene','method']):scenes.append(dict(group=name,scene=sc,method=m,**planning(q)))
        d['stop_prop']=d.stops/d.opportunities.clip(lower=1)
        d['unwritten_prop']=d.unwritten/d.steps
        for left,right in [('Full','StandardPlanner'),('Full','FixedFull'),('Split','Fixed'),('Full','Split'),('Recovery','Split'),('Feedback','Split'),('Full','Tuned')]:
            compare(d,name,left,right,['progress','contact','freeze','timeout','reached','unwritten_prop'],keys)
    save('5-22',rows);save('5-23',scenes)
if __name__=='__main__':
    acquisition()
    planners()
    save('paired_CI',contrasts)
    print('mechanism_planning_verified')
