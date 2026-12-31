"""Summarize v28's train-only probe and require all signed rows before final status."""
import json,csv
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from routegap.provenance import digest
from routegap import PLAN

OUT=Path('runs/v28/live')

def main():
    rows=read_rows(OUT/'raw.csv'); meta=json.loads((OUT/'run.json').read_text()); g=json.loads((OUT/'geometry.json').read_text())
    assert g['patch_ids_checked']==1024 and g['connector_blocks_checked']==64 and g['normalization_max_abs_error']<1e-6
    assert len(rows)==32 and len({r['id'] for r in rows})==8
    ids=[f'train-{i:04d}' for i in meta['sample_indices']]
    assert [(r['id'],r['crop'],int(r['texture'])) for r in rows]==[(i,c,int(t)) for i in ids for c,t in meta['variants']]
    for i in ids:
        subset=[r for r in rows if r['id']==i]; assert len({(r['cat'],r['dog']) for r in subset})==1
    baseline=[r for r in rows if r['crop']=='fit' and r['texture']=='0'];assert len(baseline)==8
    errors={k:max(float(r[k]) for r in baseline) for k in ('archived_margin_max_abs_error','native_full_max_abs_error')}
    assert max(errors.values())<=PLAN['tolerance']
    summary=[]
    for crop,tex in meta['variants']:
        rr=[r for r in rows if r['crop']==crop and int(r['texture'])==int(tex)];assert len(rr)==8
        for pol in ('full','far'):
            cm=np.array([float(r['cat_'+pol]) for r in rr]);dm=np.array([float(r['dog_'+pol]) for r in rr]);cc=int((cm>0).sum());dc=int((dm<=0).sum())
            entry={'crop':crop,'texture':int(tex),'policy':pol,'pairs':len(rr),'cat_correct':cc,'dog_correct':dc,'balanced_accuracy':(cc+dc)/(2*len(rr)),'mean_cat_margin':float(cm.mean()),'mean_dog_margin':float(dm.mean()),'mean_paired_evidence':float(((cm-dm)/2).mean()),'mean_midpoint':float(((cm+dm)/2).mean())}
            if pol=='far':
                for layer in (0,5,11):
                    for label in ('cat','dog'):
                        vals=[float(r[f'{label}_attn_l{layer}']) for r in rr];assert all(0<=v<=1 for v in vals)
                        entry[f'{label}_attn_l{layer}']=float(np.mean(vals))
            summary.append(entry)
    report={'status':'complete','scope':meta['scope'],'pairs':8,'condition_rows':len(rows),'scored_condition_images':64,'native_control_images':16,'geometry':g,'baseline_errors':errors,'summary':summary,'source_hashes':{f:digest(OUT/f) for f in ('raw.csv','run.json','geometry.json')}}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    columns=list(summary[-1]);
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(summary)
    for r in summary:print(r['crop'],r['texture'],r['policy'],r['cat_correct'],r['dog_correct'],f"margin {r['mean_cat_margin']:.3f}/{r['mean_dog_margin']:.3f}")
    print('Verified',len(rows),'signed rows; baseline errors',errors)
if __name__=='__main__':main()
