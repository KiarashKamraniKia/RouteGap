"""Report completed signed prefix only, including separate Train and Dev counts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from routegap.provenance import digest
from routegap.data import units
from experimental.spatial29 import POLICIES,TRAIN_INDICES,DEV_INDICES,masks,prefix_check,load_refs,reference_check

OUT=Path('runs/v29')
COMPARISONS=(('spatial_uniform','legacy_uniform'),('spatial_exterior','outside'),('spatial_exterior','far'),('spatial_exterior','near'),('spatial_uniform','spatial_exterior'))

def stats(a,draws):
    a=np.asarray(a,dtype=float); res=a[draws].mean(1);return {'mean':float(a.mean()),'lo':float(np.quantile(res,.025)),'hi':float(np.quantile(res,.975))}

def metrics(rows,p,bg):
    c=np.array([float(r[f'{bg}_cat_{p}']) for r in rows]);d=np.array([float(r[f'{bg}_dog_{p}']) for r in rows]);assert np.isfinite(c).all() and np.isfinite(d).all()
    cc=c>0;dc=d<=0
    return {'cat':cc.astype(float),'dog':dc.astype(float),'ba':(cc.astype(float)+dc.astype(float))/2,'separation':(c-d)/2,'midpoint':(c+d)/2,'cat_margin':c,'dog_margin':d}

def validate_rows(raw):
    rows=read_rows(raw);ordered=[units('train')[i] for i in TRAIN_INDICES]+[units('dev')[i] for i in DEV_INDICES];prefix_check(rows,ordered)
    refs=load_refs(ordered,digest(Path('assets/pets/clean.json')))
    for r in rows:assert abs(reference_check(r,refs[r['split']][r['id']])-float(r['archived_plain_max_abs_error']))<=1e-8
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,default=OUT/'raw.csv');ap.add_argument('--out',type=Path,default=OUT);a=ap.parse_args();rows=validate_rows(a.raw);a.out.mkdir(parents=True,exist_ok=True)
    all_metrics=[];contrasts=[]; robustness=[];geo=[];count={}
    for split,planned in [('train',160),('dev',80)]:
        rr=[r for r in rows if r['split']==split];n=len(rr);count[split]={'completed':n,'planned':planned}
        if not n:continue
        rng=np.random.default_rng(173);draws=rng.integers(0,n,size=(10000,n));ms={}
        for p in POLICIES:
            idx=[list(map(int,r[p+'_indices'].split())) for r in rr];c=np.array([int(r[p+'_center_count']) for r in rr]);occ=np.zeros((8,8),int)
            for ix in idx:
                for i in ix:occ[i//8,i%8]+=1
            geo.append({'split':split,'policy':p,'mean_center_count':float(c.mean()),'min_center_count':int(c.min()),'max_center_count':int(c.max()),'occupancy_count':occ.tolist(),'phase_count':{k:sum(r['phase']==k for r in rr) for k in sorted({r['phase'] for r in rr})}})
            for bg in ('plain','texture'):
                m=metrics(rr,p,bg);ms[p,bg]=m
                result={'split':split,'n_pairs':n,'planned':planned,'background':bg,'policy':p,'cat_correct':int(m['cat'].sum()),'dog_correct':int(m['dog'].sum()),'metrics':{k:stats(v,draws) for k,v in m.items()}}
                all_metrics.append(result)
            left,right=ms[p,'plain'],ms[p,'texture'];robustness.append({'split':split,'n_pairs':n,'policy':p,'texture_minus_plain':{k:stats(right[k]-left[k],draws) for k in left}})
        for bg in ('plain','texture'):
            for p,q in COMPARISONS:
                m,z=ms[p,bg],ms[q,bg];con={'split':split,'n_pairs':n,'background':bg,'candidate':p,'reference':q,'paired_delta':{k:stats(m[k]-z[k],draws) for k in m}}
                for label in ('cat','dog'):
                    con[label+'_fixed']=int(((z[label]==0)&(m[label]==1)).sum());con[label+'_broken']=int(((z[label]==1)&(m[label]==0)).sum())
                contrasts.append(con)
    summary={'status':'complete' if len(rows)==240 else 'partial','completed_pairs':len(rows),'planned_pairs':240,'completed_pair_backgrounds':2*len(rows),'planned_pair_backgrounds':480,'scored_image_conditions':4*len(rows),'planned_image_conditions':960,'splits':count,'raw_sha256':digest(a.raw),'archived_plain_max_abs_error':max((float(r['archived_plain_max_abs_error']) for r in rows),default=None),'batch_parity_first_pair':rows[0]['batch_parity_max_abs_error'] if rows else None,'scope':'Fixed exploratory open-cell controls; no selection, test/OOD inference or interaction measurement. Paired percentile 95% intervals, 10,000 draws, unadjusted. Partial prefixes are not the planned full-sample result.','metrics':all_metrics,'comparisons':contrasts,'robustness':robustness,'geometry':geo}
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.out/'metrics.csv').open('w',newline='') as f:
        keys=['split','n_pairs','planned','background','policy','cat_correct','dog_correct']+[f'{k}_{s}' for k in ('cat','dog','ba','separation','midpoint','cat_margin','dog_margin') for s in ('mean','lo','hi')];w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in all_metrics:w.writerow({k:r[k] for k in keys[:7]}|{f'{k}_{s}':v[s] for k,v in r['metrics'].items() for s in ('mean','lo','hi')})
    with (a.out/'contrasts.csv').open('w',newline='') as f:
        keys=['split','n_pairs','background','candidate','reference','cat_fixed','cat_broken','dog_fixed','dog_broken']+[f'{k}_{s}' for k in ('cat','dog','ba','separation','midpoint','cat_margin','dog_margin') for s in ('mean','lo','hi')];w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in contrasts:w.writerow({k:r[k] for k in keys[:9]}|{f'{k}_{s}':v[s] for k,v in r['paired_delta'].items() for s in ('mean','lo','hi')})
    print(json.dumps({k:summary[k] for k in ('status','completed_pairs','planned_pairs','splits','archived_plain_max_abs_error','batch_parity_first_pair')}))
    for r in all_metrics:print(r['split'],r['background'],r['policy'],r['cat_correct'],r['dog_correct'],f"BA={100*r['metrics']['ba']['mean']:.2f}%")
if __name__=='__main__':main()
