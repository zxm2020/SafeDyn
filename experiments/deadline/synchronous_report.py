from experiments.shared import *
import pandas as pd
R=OUT/'tables';R.mkdir(exist_ok=True)
def read(name):return pd.read_csv(O/(name+'.csv.gz'))
def save(name,rows):
    d=pd.DataFrame(rows);d.to_csv(R/(name+'.csv'),index=False,encoding='utf-8-sig')
    return d
def quant(row,field,x):
    x=x.dropna()
    row[field+'_n']=len(x)
    for f,q in [('p50',.50),('p95',.95),('p99',.99),('max',1.)]:row[f'{field}_{f}_ms']=x.quantile(q) if len(x) else np.nan
def describe(d):
    w=d.write>0;e=d.esc>0;early=(d.write-d.t0<=100_000_000)&w
    motion=((d.v.abs()>.001)|(d.w.abs()>.001))&w
    r=dict(n=len(d),escalated=e.sum(),full=(d.route=='FullCert').sum(),emergency=(d.route=='EmergencyCert').sum(),not_written=(~w).sum(),unverified=(d.route=='unverified_stop').sum(),gw_missing=(d.route=='no_write').sum(),ontime=early.sum(),late=(w&~early).sum(),written=w.sum(),motion=motion.sum(),ontime_motion=(motion&early).sum(),unsafe_window=d.unsafe.sum(),budget_over=(d.cert-d.t0>85000000).sum(),motion_unwritten=((~w)&((d.v.abs()>.001)|(d.w.abs()>.001))).sum())
    assert r['full']+r['emergency']==r['written'] and r['late']+r['ontime']+r['not_written']==len(d)
    for name,k,l,mask in [('release','t0','schedule',d.t0>0),('regular','cert','t0',d.cert>0),('to_decision','decision','esc',e&(d.decision>0)),('paired_decision','decision','esc',e&w),('to_write','write','esc',e&w),('issue_and_commit','write','decision',e&w),('gateway','write','enter',w),('validation','validated','enter',w),('commit','write','validated',w),('tick_write','write','t0',w),('tick_end','end','t0',d.t0>0)]:
        x=(d.loc[mask,k]-d.loc[mask,l])/1e6
        assert (x>=0).all()
        quant(r,name,x)
    return r
def schedule(d):
    # Four hypothetical publication contracts. Same measured durations and candidates, no physical writes.
    row=[]
    for level,block in d.groupby('level'):
        g=block.reset_index(drop=True)
        for extra in (0,20,50,100):
            finish=g.service+extra
            normal=g.regular_ok==1
            escalation=(finish>85)|(~normal)
            ready=finish.clip(upper=85)+g.emergency
            move=(g.v.abs()>.001)|(g.w.abs()>.001);emove=(g.ev.abs()>.001)|(g.ew.abs()>.001)
            stale=(finish>85)&normal
            for mode in ['Synchronous','TimeoutStop','EmergencyOnly','Full']:
                if mode=='Synchronous':
                    # A failed regular check yields a stop request. Its time is still counted.
                    chosen=finish+g.gateway;motion=normal&move;done=chosen.notna()
                elif mode=='TimeoutStop':
                    chosen=finish.clip(upper=85)+g.gateway;motion=(~escalation)&move;done=chosen<=100
                else:
                    ok=(~escalation)|(g.fallback_ok==1)
                    chosen=finish.where(~escalation,ready)+g.gateway
                    motion=move.where(~escalation,emove);done=ok&(chosen<=100)
                accepted=stale&(finish+g.gateway<=100) if mode=='EmergencyOnly' else pd.Series(False,index=g.index)
                # Without revocation a late regular result can win the single-use race if earlier than the fallback.
                won=accepted&((~done)|(finish+g.gateway<chosen))
                chosen=chosen.where(~won,finish+g.gateway);motion=motion.where(~won,move);done=done|won
                early=done&(chosen<=100)
                r=dict(level=level,delay=extra,mode=mode,n=len(g),normal_ready=normal.sum(),expired_candidate=stale.sum(),expired_won=won.sum(),written=done.sum(),ontime=early.sum(),late=(done&~early).sum(),missing=(~done).sum(),ontime_motion=(early&motion).sum(),motion_fraction=(early&motion).mean())
                quant(r,'model_write',chosen[done]);row.append(r)
    save('5-25_model',row)
if __name__=='__main__':
    for tag,stem,n in [('timing','5-25',108000),('pressure','5-24',144000)]:
        d=read(tag)
        assert len(d)==n and not d.duplicated(['seed','family','level','tick']).any()
        assert d.groupby(['seed','family','level']).size().eq(200).all()
        save(stem,[dict(family='all',level='all',**describe(d))]+[dict(family=f,level=l,**describe(q)) for (f,l),q in d.groupby(['family','level'])])
    f=read('gateway')
    assert len(f)==19200 and not f.error.sum()
    save('5-26',[dict(condition=k,n=len(q),accepted=(q.outcome=='accepted').sum(),rejected=(q.outcome!='accepted').sum(),wrong=q.error.sum()) for k,q in f.groupby('case')])
    d=read('service');assert len(d)==24000
    save('5-25_workload',[dict(level=k,n=len(q),mean_ms=q.service.mean(),p99_ms=q.service.quantile(.99),over85=(q.service>85).sum(),over100=(q.service>100).sum()) for k,q in d.groupby('level')])
    schedule(d)
    print('deadline_verified')
