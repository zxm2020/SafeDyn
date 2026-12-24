import os,sys,csv,json,hashlib,re,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src/guard'))
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
def save(name,rows):
    p=OUT/(name+'.csv')
    q=p.with_suffix('.tmp')
    with q.open('w',encoding='utf-8-sig',newline='') as fh:csv.writer(fh).writerows(rows)
    q.replace(p)
def blocks():
    seeds=(ROOT/'inputs/seeds.txt').read_text().splitlines()
    assert len(set(seeds))==len(seeds)==30
    return [[int(k)] for k in seeds]
def read(name):
    with open(OUT/(name+'.csv'),encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def counts(x,y):
    return f'{x}/{y}' if y else 'N/A'
def pct(x,y):return round(100*x/y,5) if y else 'N/A'
import numpy as np
def ratio_ci(x,y=None,seed=20261222):
    x=np.asarray(x,float)
    y=np.ones_like(x) if y is None else np.asarray(y,float)
    if not y.sum():return 'NA'
    idx=np.random.default_rng(seed).integers(len(x),size=(10000,len(x)))
    a,b=x[idx].sum(1),y[idx].sum(1)
    l,h=np.quantile(a[b>0]/b[b>0],[.025,.975])
    return f'{x.sum()/y.sum():.6f} [{l:.6f},{h:.6f}]'
