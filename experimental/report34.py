"""Paired image bootstrap, decision flips and mask changes."""
import csv
import sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

folder=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v34')
rows=read_rows(folder/'raw.csv')
assert len(rows)==len(set(r['id'] for r in rows))==100
assert max(float(r['max_error']) for r in rows)<=.002
draw=np.random.default_rng(173).integers(100,size=(10000,100))
sides=('positive','negative')
methods=('qc','route_rescue','shuffle_rescue','excess','shuffle_excess')
out=[]
for k in (8,16):
    def masks(m):
        return [[set(r[f'{s}_{k}_{m}_indices'].split()) for s in sides] for r in rows]
    def margins(m):
        return np.array([[float(r[f'{s}_{k}_{m}']) for s in sides] for r in rows])
    def ok(m):
        return (margins(m)>0)==[True,False]
    for m in methods:
        idx=masks(m)
        assert all(len(x)==k for pair in idx for x in pair)
        v=ok(m)
        rec=dict(k=k,method=m,recall=int(v[:,0].sum()),specificity=int(v[:,1].sum()),
                 BA=v.sum()/2,positive_margin_change_vs_qc=(margins(m)-margins('qc'))[:,0].mean(),
                 target_cells=sum(len(pair[0]&set(r['source'].split())) for r,pair in zip(rows,idx)))
        refs=['qc','route_rescue','shuffle_excess']
        for ref in refs:
            z=ok(ref)
            delta=(v.mean(1)-z.mean(1))*100
            ci=np.quantile(delta[draw].mean(1),[.025,.975])
            swaps=[len(a-b) for pair,other in zip(idx,masks(ref)) for a,b in zip(pair,other)]
            for name,val in dict(delta=delta.mean(),low=ci[0],high=ci[1],fixed=(v&~z).sum(),
                                 lost=(z&~v).sum(),same_masks=swaps.count(0),avg_swaps=np.mean(swaps)).items():
                rec[name+'_vs_'+ref]=val
        out.append(rec)
with (folder/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
print('Maximum replay discrepancy',max(float(r['max_error']) for r in rows))
