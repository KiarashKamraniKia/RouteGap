"""Recompute v35 paired summaries without inference."""
import csv
import sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from experimental.v35 import METHODS, BUDGETS

folder=Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v35')
rows=read_rows(folder/'raw.csv')
assert len(rows)==len(set(r['id'] for r in rows))==100
assert max(float(r['max_error']) for r in rows)<=.002
assert all(abs(float(r['mean_attention_excess'])-float(r['mean_matched']))<1e-7 for r in rows)
draw=np.random.default_rng(173).integers(100,size=(10000,100))
sides=('positive','negative')
out=[]
for k in BUDGETS:
    def masks(m):
        return [[set(r[f'{s}_{k}_{m}_indices'].split()) for s in sides] for r in rows]
    def margins(m):
        return np.array([[float(r[f'{s}_{k}_{m}']) for s in sides] for r in rows])
    def correct(m):
        return (margins(m)>0)==[True,False]
    null=np.mean([correct(m) for m in METHODS[-3:]],axis=0)
    refs={'qc':correct('qc'),'excess':correct('excess'),'mean_shuffles':null}
    for m in (*METHODS,'mean_shuffles'):
        v=correct(m) if m!='mean_shuffles' else null
        rec=dict(k=k,method=m,recall_pct=100*v[:,0].mean(),specificity_pct=100*v[:,1].mean(),
                 BA_pct=100*v.mean())
        if m!='mean_shuffles':
            idx=masks(m)
            assert all(len(x)==k and all(0<=int(t)<64 for t in x) for pair in idx for x in pair)
            rec.update(positive_margin_delta_vs_qc=(margins(m)-margins('qc'))[:,0].mean(),
                       annotated_cells=sum(len(pair[0]&set(r['source'].split())) for r,pair in zip(rows,idx)))
        else:
            rec.update(positive_margin_delta_vs_qc='',annotated_cells='')
        for ref,z in refs.items():
            delta=(v.mean(1)-z.mean(1))*100
            ci=np.quantile(delta[draw].mean(1),[.025,.975])
            for key,val in dict(delta=delta.mean(),low=ci[0],high=ci[1]).items():
                rec[key+'_vs_'+ref]=val
            if ref!='mean_shuffles' and m!='mean_shuffles':
                swap=[len(a-b) for pair,other in zip(idx,masks(ref)) for a,b in zip(pair,other)]
                metrics=dict(fixed=(v&~z).sum(),lost=(z&~v).sum(),same_masks=swap.count(0),avg_swaps=np.mean(swap))
            else:
                metrics={key:'' for key in ('fixed','lost','same_masks','avg_swaps')}
            for key,val in metrics.items():
                rec[key+'_vs_'+ref]=val
        out.append(rec)
with (folder/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('Maximum replay error:',max(float(r['max_error']) for r in rows))
for r in out:
    print(f"K={r['k']:2} {r['method']:18} BA={r['BA_pct']:5.2f} recall={r['recall_pct']:5.1f} specificity={r['specificity_pct']:5.1f} delta_vs_QC={r['delta_vs_qc']:+.2f} delta_vs_v34={r['delta_vs_excess']:+.2f}")
