"""Unadjusted paired intervals. Columns and rows are zero-based."""
import csv
import numpy as np
from experimental.position30 import D,M
from routegap.storage import read_rows

def main():
    rows=read_rows(D/'raw.csv')
    assert len(rows)==len({r['id'] for r in rows})==240
    with (D/'summary.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('split background mask cat dog BA'.split())
        for split,n in [('train',160),('dev',80)]:
            sub=[r for r in rows if r['split']==split]
            assert len(sub)==n
            ix=np.random.default_rng(173).integers(n,size=(10000,n))
            for bg in ('plain','texture'):
                ba={}
                for k in [*M,'full']:
                    c,d=np.array([[float(r[f'{bg}_{label}_{k}']) for r in sub] for label in ('cat','dog')])
                    ba[k]=((c>0)*1.+(d<=0))/2
                    w.writerow([split,bg,k,sum(c>0),sum(d<=0),ba[k].mean()])
                for name,x in [('grid_even_minus_odd_columns',(ba['g00']+ba['g10']-ba['g01']-ba['g11'])/2),('vertical_minus_horizontal',sum(ba['v'+str(i)]-ba['h'+str(i)] for i in range(4))/4)]:
                    print(split,bg,name,x.mean(),*np.percentile(x[ix].mean(1),[2.5,97.5]))
    print('max_error',max(float(r['error']) for r in rows))
if __name__=='__main__':main()
