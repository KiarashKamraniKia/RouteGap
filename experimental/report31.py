import csv,numpy as np
from experimental.swap31 import D,read_rows,cases,units

def main():
    rows=read_rows(D/'raw.csv')
    assert len(rows)==240 and [r['id'] for r in rows]==[u['id'] for u in units('train')[::2]+units('dev')]
    print('max reference error',max(float(r['error']) for r in rows))
    with (D/'scores.csv').open('w') as f,(D/'effects.csv').open('w') as g:
        w,t=csv.writer(f),csv.writer(g)
        w.writerow('split order bg case n cat_correct dog_correct ba cat_margin dog_margin'.split())
        t.writerow('split order bg effect metric mean lo hi'.split())
        for split in ('train','dev'):
            rr=[r for r in rows if r['split']==split]
            ix=np.random.default_rng(173).integers(len(rr),size=(10000,len(rr)))
            for o in ('orig','rev'):
                for bg in ('plain','texture'):
                    x={}
                    for k in cases:
                        c,d=np.array([[float(r[f'{o}_{bg}_{a}_{k}']) for r in rr] for a in ('cat','dog')])
                        assert np.isfinite([c,d]).all()
                        ba=((c>0)*1.+(d<=0))/2
                        x[k]=np.array([c>0,d<=0,ba,c,d])
                        w.writerow([split,o,bg,k,len(c),sum(c>0),sum(d<=0),ba.mean(),c.mean(),d.mean()])
                    a,b,c,d=[x[k] for k in ('aa','ab','ba','bb')]
                    for name,v in [('features',(a+b-c-d)/2),('positions',(a+c-b-d)/2),('interaction',a-b-c+d),('compact_gap',x['ac']-x['bc']),('reverse_gap',x['ar']-x['br'])]:
                        for metric,y in zip(('cat','dog','ba','cat_margin','dog_margin'),v):
                            t.writerow([split,o,bg,name,metric,y.mean(),*np.percentile(y[ix].mean(1),[2.5,97.5])])
if __name__=='__main__':main()
