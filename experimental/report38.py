"""Paired held-out contrasts and single-question CPU cost estimates."""
import csv,json,sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

folder=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v38')
rows=read_rows(folder/'raw.csv')
meta=json.loads((folder/'manifest.json').read_text())
assert len(rows)==len({r['id'] for r in rows})==100
assert [r['id'] for r in rows]==[r['id'] for r in meta]
assert max(float(r['error']) for r in rows)<.002
draw=np.random.default_rng(173).integers(100,size=(10000,100))
def columns(name):
    v=np.array([[float(r[s+'_'+name]) for s in ('positive','negative')] for r in rows])
    assert np.isfinite(v).all()
    return v

def correct(m):
    return (columns(m)>0)==[True,False]

def interval(x):
    return np.quantile(x[draw].mean(1),[.025,.975])

vision=np.array([float(r['vision_s']) for r in rows])[:,None]
def total(m):
    return vision+columns(m+'_s')

out=[]
for m in ('full','qc','gradient'):
    v=correct(m)
    ba=v.mean(1)*100
    lo,hi=interval(ba)
    t=total(m)
    rec=dict(method=m,k=64 if m=='full' else 8,recall_pct=int(v[:,0].sum()),
             specificity_pct=int(v[:,1].sum()),BA_pct=ba.mean(),low=lo,high=hi,
             mean_total_ms=1000*t.mean(),median_total_ms=1000*np.median(t),
             p95_total_ms=1000*np.quantile(t,.95),mean_decode_path_ms=1000*columns(m+'_s').mean(),
             mean_vision_ms=1000*vision.mean(),mean_backward_ms=1000*columns('backward_s').mean() if m=='gradient' else 0)
    for ref in ('qc','full'):
        w=correct(ref)
        delta=ba-100*w.mean(1)
        low,high=interval(delta)
        dt=(t-total(ref)).mean(1)*1000
        l,h=interval(dt)
        for key,val in dict(delta_pp=delta.mean(),delta_low=low,delta_high=high,
                            fixed=(v&~w).sum(),lost=(~v&w).sum(),mean_time_ratio=t.mean()/total(ref).mean(),
                            mean_delta_ms=dt.mean(),time_low=l,time_high=h).items():
            rec[key+'_vs_'+ref]=val
    out.append(rec)
with (folder/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('Max parity error',max(float(r['error']) for r in rows))
