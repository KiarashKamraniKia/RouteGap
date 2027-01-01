"""Summarize v36 signed rows and paired image-level uncertainty."""
import csv,json,sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from routegap.provenance import digest

D=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v36')
rows=read_rows(D/'raw.csv')
samples=json.loads((D/'manifest.json').read_text())
meta=json.loads((D/'run.json').read_text())
assert digest(D/'manifest.json')==meta['manifest_sha256']
assert len(rows)==len(samples)==40
assert [r['id'] for r in rows]==[s['id'] for s in samples]
assert max(max(float(r['parity_error']),float(r['zero_error'])) for r in rows)<.002
assert float(rows[0]['legacy_error'])<.002
N=len(rows)

def ci(a):
    a=np.array(a,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean='',low='',high='')
    draw=np.random.default_rng(173).integers(len(a),size=(10000,len(a)))
    q=np.quantile(a[draw].mean(1),[.025,.975])
    return dict(n=len(a),mean=a.mean(),low=q[0],high=q[1])

def vals(side,b):
    return np.array([float(r[f'{side}_{b}']) for r in rows])

def vec(side,region,metric):
    x=np.array([json.loads(r[f'{side}_{region}_{metric}']) for r in rows])
    assert x.shape==(N,8) and np.isfinite(x).all()
    return x

def ranks(x):
    _,inv,counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inv]

def spearman(a,b):
    a,b=ranks(a),ranks(b)
    if a.std()==0 or b.std()==0:return np.nan
    return np.corrcoef(a,b)[0,1]

def rho(a,b):
    return np.array([spearman(x,y) for x,y in zip(a,b)])

def save(name,a):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)

group=[]
paired={}
for side in ('positive','negative'):
    o=vals(side,'11')
    effects={'target_pixel_removal':o-vals(side,'target_ref'),
             'sham_pixel_removal':o-vals(side,'sham_ref'),
             'target_direct_replay':o-vals(side,'01'),
             'target_indirect_replay':o-vals(side,'10'),
             'sham_direct_replay':o-vals(side,'sham01'),
             'target_direct_given_indirect_closed':vals(side,'10')-vals(side,'00'),
             'interaction':o-vals(side,'01')-vals(side,'10')+vals(side,'00')}
    effects['target_minus_sham_pixels']=effects['target_pixel_removal']-effects['sham_pixel_removal']
    effects['target_minus_sham_direct']=effects['target_direct_replay']-effects['sham_direct_replay']
    paired[side]=effects
    for name,a in effects.items():
        group.append(dict(query=side,contrast=name,**ci(a),positive_n=int((a>0).sum()),absolute_mean=np.abs(a).mean()))
for key in ('target_direct_replay','target_pixel_removal','target_minus_sham_direct'):
    a=paired['positive'][key]-paired['negative'][key]
    group.append(dict(query='positive_minus_negative',contrast=key,**ci(a),positive_n=int((a>0).sum()),absolute_mean=np.abs(a).mean()))
save('group_effects.csv',group)

predictors=('attention','value','similarity','distance','query_utility','grad_norm','value_query','value_grad','feature_delta','directional')
summary=[]
for side in ('positive','negative'):
 for region in ('target','sham'):
    effect=vec(side,region,'effect')
    feature=vec(side,region,'feature_delta')
    for response,y in [('effect_abs',np.abs(effect)),('feature_delta',feature)]:
        for method in predictors:
            if response=='feature_delta' and method in ('feature_delta','directional'):continue
            x=vec(side,region,method)
            if method=='directional':x=np.abs(x)
            score=rho(x,y)
            att=rho(vec(side,region,'attention'),y)
            diff=ci(score-att)
            summary.append(dict(query=side,region=region,outcome=response,predictor=method,**ci(score),
                                delta_vs_attention=diff['mean'],delta_low=diff['low'],delta_high=diff['high']))
    pred=vec(side,region,'directional')
    summary.append(dict(query=side,region=region,outcome='effect_signed',predictor='directional',**ci(rho(pred,effect)),
                        delta_vs_attention='',delta_low='',delta_high=''))
save('predictors.csv',summary)

audit=[]
for branch in ('11','10','01','00','target_ref','sham01','sham_ref'):
    pos=vals('positive',branch)>0; neg=vals('negative',branch)<=0
    audit.append(dict(branch=branch,positive_pct=100*pos.mean(),negative_pct=100*neg.mean(),BA_pct=50*(pos.mean()+neg.mean())))
save('readout_decisions.csv',audit)
print('Completed',N,'images; max parity',max(float(r['parity_error']) for r in rows),'max 00 error',max(float(r['zero_error']) for r in rows),'legacy',rows[0]['legacy_error'])
for a in group:
    if a['query']=='positive':print(a)
for a in summary:
    if a['query']=='positive' and a['region']=='target':print(a)

paired_scores=[]
for side in ('positive','negative'):
    for region in ('target','sham'):
        y=np.abs(vec(side,region,'effect'))
        for m,ref in (('value_grad','grad_norm'),('value_query','query_utility'),('value','attention')):
            d=rho(vec(side,region,m),y)-rho(vec(side,region,ref),y)
            paired_scores.append(dict(query=side,region=region,method=m,reference=ref,**ci(d)))
save('paired_predictors.csv',paired_scores)
