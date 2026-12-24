from pathlib import Path
import time,sys,os,hashlib,json,gzip,csv,math,random
import numpy as np
from multiprocessing import Pool
from src.common import ROOT
from src import engine as E, controller as G, digital as D
OUT = ROOT / "results" / "controls"
from src.engine import T,RobotState,norm,update,world,seeds,brake
from src.gateway import Gateway
O=OUT/'data'
O.mkdir(parents=True, exist_ok=True)
FRESH=list(range(111001,111031))
def dispatch(name,head,jobs,fn,workers=16):
    target=O/(name+'.csv.gz')
    tmp=target.with_suffix('.part')
    print(name,len(jobs),'start',flush=True)
    with Pool(workers) as pool,gzip.open(tmp,'wt',newline='',compresslevel=3) as f:
        w=csv.writer(f);w.writerow(head.split())
        ct=0
        for j,rows in enumerate(pool.imap_unordered(fn,jobs,chunksize=1)):
            for row in rows:
                assert len(row)==len(head.split()),(row,head)
                w.writerow(row);ct+=1
            if j%50==0:print(name,j+1,len(jobs),ct,flush=True);f.flush()
    tmp.replace(target)
    print(name,ct,'done',flush=True)
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True))
