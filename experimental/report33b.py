"""Summarize paired COCO pilot predictions with image-cluster bootstrap."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

OUT=Path('runs/v33b')
METHODS=('random','uniform','relevance','visual','qc','route_add','route_rescue','shuffle_rescue')
BUDGETS=(8,16)

def report(rows):
    n=len(rows)
    assert n>0
    boot=np.random.default_rng(173).integers(n,size=(10000,n))
    stats=[]
    def pair(name):
        return np.array([[float(r['positive_'+name]),float(r['negative_'+name])] for r in rows])
    def correct(x):
        return np.column_stack((x[:,0]>0,x[:,1]<=0))
    def mean_ci(d):
        return [float(d.mean()*100),*map(float,np.quantile(d[boot].mean(1)*100,[.025,.975]))]
    for k in (64,*BUDGETS):
        methods=('full',) if k==64 else METHODS
        ref=correct(pair('full' if k==64 else f'{k}_qc')).mean(1)
        for m in methods:
            name=m if m=='full' else f'{k}_{m}'
            a=pair(name)
            ok=correct(a)
            score=ok.mean(1)
            v=score-ref
            ba,lo,hi=mean_ci(score)
            d,dlo,dhi=mean_ci(v)
            rec=dict(budget=k,method=m,n_images=n,positive_recall_pct=100*ok[:,0].mean(),
                     negative_specificity_pct=100*ok[:,1].mean(),balanced_accuracy_pct=ba,
                     ba_ci95_low=lo,ba_ci95_high=hi,delta_vs_qc_pp=d,
                     delta_ci95_low=dlo,delta_ci95_high=dhi,
                     both_correct_pct=100*ok.all(1).mean(),
                     rank_pct=100*(a[:,0]>a[:,1]).mean(),
                     mean_positive_margin=a[:,0].mean(),
                     mean_negative_margin=a[:,1].mean(),
                     mean_pair_gap=(a[:,0]-a[:,1]).mean())
            if k<64:
                overlaps=[];hit=[]
                for r in rows:
                    gt=set(map(int,r['source'].split()))
                    kept=set(map(int,r['positive_'+name+'_indices'].split()))
                    qc=set(map(int,r[f'positive_{k}_qc_indices'].split()))
                    overlaps.append(len(gt&kept)/len(gt))
                    hit.append(len(qc&kept)/k)
                rec['source_token_coverage_pct']=100*np.mean(overlaps)
                rec['mask_overlap_with_qc_pct']=100*np.mean(hit)
            else:
                rec['source_token_coverage_pct']=100.
                rec['mask_overlap_with_qc_pct']=''
            stats.append(rec)
    return stats

def main():
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true')
    a=p.parse_args()
    rows=read_rows(OUT/'raw.csv')
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert [r['id'] for r in rows]==[r['id'] for r in manifest[:len(rows)]]
    if a.complete: assert len(rows)==100
    stats=report(rows)
    for s in stats:
        print(f"{s['budget']:2} {s['method']:15} {s['balanced_accuracy_pct']:5.1f}% "
              f"yes {s['positive_recall_pct']:5.1f} no {s['negative_specificity_pct']:5.1f} "
              f"delta {s['delta_vs_qc_pp']:+5.1f} [{s['delta_ci95_low']:+5.1f},{s['delta_ci95_high']:+5.1f}] "
              f"rank {s['rank_pct']:5.1f}")
    if a.complete:
        with (OUT/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)

if __name__=='__main__':main()
