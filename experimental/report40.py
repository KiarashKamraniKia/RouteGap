"""Audit signed v40 data and write a CSV summary to stdout."""
import csv,json,sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from routegap.provenance import digest

def summary(folder):
    cfg=json.loads((folder/'run.json').read_text())
    for name in ['weights.json','manifest.json']:
        assert digest(folder/name)==cfg['sha256']['runs/v40/'+name]
    rows=read_rows(folder/'raw.csv')
    assert len(rows)==len(set(r['id'] for r in rows))==100
    assert [r['id'] for r in rows]==[r['id'] for r in json.loads((folder/'manifest.json').read_text())]
    draw=np.random.default_rng(173).integers(100,size=(10000,100))
    def mat(k):
        x=np.array([[float(r[s+'_'+k]) for s in ('positive','negative')] for r in rows])
        assert np.isfinite(x).all()
        return x
    def mask(r,s,m):
        a=list(map(int,r[s+'_'+m+'_idx'].split()))
        assert a==sorted(set(a)) and 0<=min(a)<=max(a)<64 and len(a)==(64 if m=='full' else 8)
        return set(a)
    def acc(m):
        return ((mat(m)>0)==[True,False]).astype(int)
    def timing(m):
        key='routes' if m in ('route','shuffle') else 'plain'
        vision=np.array([float(r[key]) for r in rows])[:,None]
        assert (vision>0).all() and (mat(m+'_s')>mat(m+'_sel')).all()
        return 1000*(vision+mat(m+'_s'))
    def contrast(dest,k,x):
        lo,hi=np.quantile(x.mean(1)[draw].mean(1),[.025,.975])
        dest.update({k:x.mean(),k+'_lo':lo,k+'_hi':hi})
    for m in cfg['methods']:
        a=acc(m)
        t=timing(m)
        overlaps=[len(mask(r,s,m)&mask(r,s,'teacher')) for r in rows for s in ('positive','negative')]
        d=dict(method=m,BA=100*a.mean(),recall=a[:,0].sum(),specificity=a[:,1].sum(),
               mean_overlap_of_8=np.mean(overlaps) if m!='full' else '',
               selector_ms=1000*mat(m+'_sel').mean(),decoder_path_ms=1000*mat(m+'_s').mean(),
               vision_ms=t.mean()-1000*mat(m+'_s').mean(),total_ms=t.mean(),p95_ms=np.quantile(t,.95),
               fixed_vs_teacher=(a>acc('teacher')).sum(),lost_vs_teacher=(a<acc('teacher')).sum())
        for ref in ('teacher','full','base','shuffle'):
            contrast(d,'pp_vs_'+ref,100*(a-acc(ref)))
            contrast(d,'ms_vs_'+ref,t-timing(ref))
        yield d

if __name__=='__main__':
    data=list(summary(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v40')))
    w=csv.DictWriter(sys.stdout,fieldnames=data[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
