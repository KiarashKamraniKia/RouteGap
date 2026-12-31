import csv,json
from pathlib import Path
import numpy as np
from . import PLAN as P
from .data import select
from .storage import read_rows
from scipy.stats import binomtest

def ci(x,draws):
    x=np.asarray(x,dtype=float)
    l,h=np.quantile(x[draws].mean(axis=1),[.025,.975])
    return dict(mean=float(x.mean()),lo=float(l),hi=float(h))

def decide(full,joint,signal,rank,est):
    if full<P['full_ba'] or joint<P['full_joint']:return 'STOP_BASE'
    if signal<P['signal'] or rank<P['rank']:return 'STOP_SIGNAL'
    delta=P['min_abs_interaction']
    if abs(est['mean'])>=delta and (est['lo']>0 or est['hi']<0):return 'GO'
    if est['lo']>-delta and est['hi']<delta:return 'STOP_SMALL'
    return 'STOP_UNCERTAIN'

def evaluate(folder):
    folder=Path(folder)
    meta=json.loads((folder/'run.json').read_text())
    if P!=meta['config']:raise ValueError('plan mismatch')
    args=meta['args'];split=args['split'];n=P['n'][split]
    rows=read_rows(folder/'raw.csv')
    if [r['id'] for r in rows]!=[f'{split}-{i:04d}' for i in range(n)]:raise ValueError('partial or duplicated run')
    if meta.get("schema")==2:
        for r in rows:
            if "row_sha256" not in r:
                raise ValueError("Missing v2 row digest")
            for cell in ("11","10","01","00"):
                for image in ("a","b"):
                    logits=np.array([float(r[f"logit_{image}_{cell}_{label}"]) for label in ("cat","dog")],dtype=np.float32)
                    if not np.isfinite(logits).all() or float(logits[0]-logits[1])!=float(r[f"{image}_{cell}"]):
                        raise ValueError("Logits and stored margin disagree")
    required={"11","10","01","00","full","near","uniform","random","oracle","outside","blank"}
    if {k[2:] for k in rows[0] if k.startswith("d_")}!=required:
        raise ValueError("Missing or unexpected experimental condition")
    names=[r[l] for r in rows for l in ('cat','dog') if r[l]]
    if len(set(names))!=len(names) or len(names)!=n*(1 if split=='ood' else 2):raise ValueError('invalid units')
    def values(k):
        x=np.asarray([float(r[k]) for r in rows])
        if not np.isfinite(x).all():raise ValueError('nonfinite data')
        return x
    for r in rows:
        idx=list(map(int,r['indices'].split()))
        if (idx!=sorted(idx) or not set(idx)<=set(range(64)) or int(r['k'])!=len(idx) or len(idx)!=args['k'] or len(idx)!=len(set(idx)) or
            set(idx)&set(select('oracle',16)) or int(r['kept_len'])!=int(r['full_len'])-64+len(idx)):
            raise ValueError('support integrity')
        if args['policy']!='outside' and idx!=select(args['policy'],args['k']):raise ValueError('wrong support')
    rng=np.random.default_rng(P['seed']);draws=rng.integers(n,size=(P['bootstrap'],n))
    checks=[]
    for i,r in enumerate(rows):
        for k in ("native_err","pruned_err"):
            if i==0 or meta.get("schema")==2 or r[k]!="":
                value=float(r[k])
                if not np.isfinite(value) or value<0:raise ValueError("Invalid native error")
                checks.append(value)
    native=max(checks)
    null_values=values('null_err')
    if np.any(null_values<0):raise ValueError('Invalid closure error')
    null=float(max(null_values))
    if not np.isfinite(native) or native>P['tolerance'] or (args['window']=='all' and null>P['tolerance']):
        raise ValueError('invalid control')
    result=dict(n=n,split=split,control_max=null,native_max=native,seconds=float(values('sec').sum()),methods={})
    D={};joint={}
    for k in [k[2:] for k in rows[0] if k.startswith('d_')]:
        a,b=values('a_'+k),values('b_'+k)
        if split=='ood':
            sign=np.array([1 if r['cat'] else -1 for r in rows])
            d=sign*(a-b); correct=((a>0)==(sign==1)).astype(float)
        else:
            d=(a-b)/2;correct=((a>0).astype(float)+(b<=0).astype(float))/2
            joint[k]=(a>0)&(b<=0)
        if not np.allclose(d,values('d_'+k),atol=1e-6):raise ValueError('bad contrast')
        D[k]=d
        m=dict(d=ci(d,draws),rank=ci(d>0,draws),accuracy=ci(correct,draws))
        if split!='ood':m.update(joint=ci(joint[k],draws),cat_acc=float((a>0).mean()),dog_acc=float((b<=0).mean()))
        result['methods'][k]=m
    diff=D['11']-D['10']-D['01']+D['00']
    if not np.allclose(diff,values('interaction')):raise ValueError('bad interaction')
    result.update(interaction=ci(diff,draws),sd=float(diff.std(ddof=1)),median=float(np.median(diff)),
                  route10=ci(D['10']-D['00'],draws),route01=ci(D['01']-D['00'],draws),
                  conditional10=ci(D['11']-D['01'],draws),decision='DIAGNOSTIC_ONLY')
    if split!='ood':
        b=int((joint['11']&~joint['near']).sum());c=int((~joint['11']&joint['near']).sum())
        result['paired_joint_11_vs_near']=dict(b=b,c=c,exact_p=binomtest(b,b+c).pvalue if b+c else 1.0)
    if (split in ('pilot','test') and all(args[k]==v for k,v in P['primary'].items()) and
        args['window']=='all' and not any(args[k] for k in ('compact','texture','neutral','reverse'))):
        m=result['methods'];result['decision']=decide(m['full']['accuracy']['mean'],m['full']['joint']['mean'],
                                     m['11']['d']['mean'],m['11']['rank']['mean'],result['interaction'])
    return result

def require_pilot(folder: Path) -> None:
    result=evaluate(folder)
    if result["split"]!="pilot" or result["decision"]!="GO":
        raise ValueError("A complete primary 48-pair pilot GO is required")
