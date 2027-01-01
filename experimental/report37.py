"""Paired image bootstrap for the fixed v37 comparison."""
import csv,sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

d=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v37')
rows=read_rows(d/'raw.csv')
assert len(rows)==len(set(r['id'] for r in rows))==100
assert max(float(r['error']) for r in rows)<.002
draw=np.random.default_rng(173).integers(100,size=(10000,100))
out=[]
for k in (8,16):
    def correct(m):
        suffix='full' if m=='full' else f'{k}_{m}'
        margins=np.array([[float(r[s+'_'+suffix]) for s in ('positive','negative')] for r in rows])
        assert np.isfinite(margins).all()
        return (margins>0)==[True,False]
    for m in ('full','random','qc','gradient','qc_grad','directional','shuffled'):
        a=correct(m)
        rec=dict(budget=k,method=m,actual_tokens=64 if m=='full' else k,
                 recall=int(a[:,0].sum()),specificity=int(a[:,1].sum()),BA=a.sum()/2)
        for ref in ('qc','gradient','qc_grad','shuffled'):
            b=correct(ref)
            delta=100*(a.mean(1)-b.mean(1))
            lo,hi=np.quantile(delta[draw].mean(1),[.025,.975])
            for key,val in dict(delta=delta.mean(),low=lo,high=hi,fixed=(a&~b).sum(),lost=(b&~a).sum()).items():
                rec[key+'_vs_'+ref]=val
        out.append(rec)
        print(k,m,rec['BA'],rec['recall'],rec['specificity'])
with (d/'summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=out[0])
    writer.writeheader()
    writer.writerows(out)
print('max error',max(float(r['error']) for r in rows))
for key in ('forward_s','backward_s'):
    print(key,np.median([float(r[s+'_'+key]) for r in rows for s in ('positive','negative')]))
