"""Summarize signed v39 rows on stdout, including from a published checkout."""
import csv, json, sys
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

def summarize(folder):
    rows=read_rows(folder/'raw.csv')
    cfg=json.loads((folder/'run.json').read_text())
    assert len(rows)==len({r['id'] for r in rows})==100
    draws=np.random.default_rng(173).integers(100,size=(10000,100))
    def data(key,typ=float):
        return np.array([[typ(r[s+'_'+key]) for s in ('positive','negative')] for r in rows])
    def ci(x):
        return np.quantile(x.mean(1)[draws].mean(1),[.025,.975])
    def correct(m):
        return ((data(m)>0)==[True,False]).astype(int)
    vision=np.array([float(r['vision_s']) for r in rows])[:,None]*1000
    original=correct('original')
    ref=data('original_s')*1000
    skipped=abs(data('gate_full'))>=cfg['threshold']
    assert np.array_equal(data('gate_idx',str)=='all',skipped)
    assert np.allclose(data('gate'),np.where(skipped,data('full'),data('binary')),rtol=0,atol=2e-3)
    for m in cfg['methods']:
        v=correct(m)
        decode=data(m+'_s')*1000
        back=data(m+'_back')*1000
        masks=data(m+'_idx',str)
        assert (decode>back).all() and (back>=0).all()
        assert np.array_equal(back>0,masks!='all')
        delta=(v-original)*100
        lo,hi=ci(delta)
        tl,th=ci(ref-decode)
        total=decode+vision
        record=dict(method=m,BA_pct=100*v.mean(),recall_pct=v[:,0].sum(),specificity_pct=v[:,1].sum(),
                    delta_pp=delta.mean(),lo=lo,hi=hi,fixed=(delta>0).sum(),lost=(delta<0).sum(),
                    backward_calls=(back>0).sum(),mean_backward_ms=back.mean(),
                    mean_decoder_ms=decode.mean(),mean_vision_ms=vision.mean(),mean_total_ms=total.mean(),
                    p95_ms=np.quantile(total,.95),saved_ms=(ref-decode).mean(),saved_lo=tl,saved_hi=th,
                    total_reduction_pct=100*(ref-decode).mean()/(ref+vision).mean(),
                    backward_reduction_pct=100*(1-back.mean()/(1000*data('original_back').mean())),
                    decoder_reduction_pct=100*(1-decode.mean()/ref.mean()),
                    same_masks=(masks==data('original_idx',str)).sum(),
                    max_abs_margin_change=abs(data(m)-data('original')).max(),
                    skipped_pos=(back[:,0]==0).sum(),skipped_neg=(back[:,1]==0).sum())
        yield record

if __name__=='__main__':
    records=list(summarize(Path(sys.argv[1] if len(sys.argv)>1 else 'runs/v39')))
    writer=csv.DictWriter(sys.stdout,fieldnames=records[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
