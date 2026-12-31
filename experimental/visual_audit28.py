"""v28 offline visual pipeline audit: signed archived rows, no model calls or retuning."""
from __future__ import annotations
import ast, csv, hashlib, json, random
from pathlib import Path
import numpy as np
from routegap.storage import read_rows

ROOT=Path('.')
OUT=Path('runs/v28')
POLICIES=('11','full','near','uniform','random','oracle','outside','blank')
CENTER={8*r+c for r in range(2,6) for c in range(2,6)}

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extract_select():
    # The exact registered pure-Python selector, isolated from the torch import.
    tree=ast.parse(Path('routegap/data.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='select')
    ns={'random':random}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'routegap/data.py','exec'),ns)
    return ns['select']

def verify_inputs():
    dirs=[Path('runs/test'),Path('runs/ablation_texture')]
    metas=[json.loads((d/'run.json').read_text()) for d in dirs]
    a,b=metas
    for k in ('code_sha256','config','dataset_sha256','manifest_sha256','packages','torch','transformers','device'):
        assert a[k]==b[k],k
    args=lambda m:{k:v for k,v in m['args'].items() if k not in ('out','texture')}
    assert args(a)==args(b) and not a['args']['texture'] and b['args']['texture']
    assert a['args']['policy']=='far' and a['args']['k']==16 and a['args']['mode']=='replay' and a['args']['window']=='all'
    manifest=Path('verification_v2/data/clean.json')
    assert digest(manifest)==a['manifest_sha256']
    for p,h in a['code_sha256'].items(): assert digest(p)==h,p
    units=[r for r in json.loads(manifest.read_text()) if r['split']=='test']
    rows=[read_rows(d/'raw.csv') for d in dirs]
    assert len(units)==len(rows[0])==len(rows[1])==600
    for u,x,y in zip(units,*rows,strict=True):
        for k in ('id','cat','dog'): assert u[k]==x[k]==y[k],(u['id'],k)
        for k in ('k','indices','full_len','kept_len'): assert x[k]==y[k],(u['id'],k)
        assert x['row_sha256'] and y['row_sha256']
        for r in (x,y):
            for k in ('native_err','pruned_err','null_err'): assert float(r[k])<=a['config']['tolerance']
            for p in ('11','10','01','00'):
                v=[float(r[f'{side}_{p}']) for side in ('a','b')]
                reconstructed=[float(r[f'logit_{side}_{p}_cat'])-float(r[f'logit_{side}_{p}_dog']) for side in ('a','b')]
                assert np.allclose(v,reconstructed,atol=1e-5,rtol=0)
                assert np.isclose((v[0]-v[1])/2,float(r[f'd_{p}']),atol=1e-5,rtol=0)
            assert abs(float(r['interaction'])-sum(float(r[f'd_{p}'])*sg for p,sg in [('11',1),('10',-1),('01',-1),('00',1)]))<1e-5
    return dirs,metas,units,rows

def summary(values,draws):
    x=np.asarray(values,dtype=float); means=x[draws].mean(axis=1)
    return {'mean':float(x.mean()),'lo':float(np.quantile(means,.025)),'hi':float(np.quantile(means,.975))}

def paired_metrics(rows,draws):
    result=[]
    for p in POLICIES:
        margins=[np.array([[float(r[f'a_{p}']),float(r[f'b_{p}'])] for r in rr]) for rr in rows]
        for x in margins: assert np.isfinite(x).all()
        a,b=margins
        # Preserve run's prediction rule: margin >0 -> cat, else dog.
        ok=[np.column_stack((x[:,0]>0,x[:,1]<=0)) for x in margins]
        before,after=ok
        # Blank is a shared identical reference, not an image classifier; same statistics are diagnostic only.
        m=lambda x,c:{'cat_recall':c[:,0], 'dog_recall':c[:,1], 'balanced_accuracy':c.mean(1), 'cat_margin':x[:,0], 'dog_margin':x[:,1], 'paired_evidence':(x[:,0]-x[:,1])/2, 'midpoint':(x[:,0]+x[:,1])/2}
        left,right=m(a,before),m(b,after)
        entry={'policy':p,'n_pairs':len(a),'transitions':{'cat_fixed':int((~before[:,0]&after[:,0]).sum()),'cat_broken':int((before[:,0]&~after[:,0]).sum()),'dog_fixed':int((~before[:,1]&after[:,1]).sum()),'dog_broken':int((before[:,1]&~after[:,1]).sum())}}
        entry['metrics']={k:{'base':summary(left[k],draws),'texture':summary(right[k],draws),'delta':summary(np.asarray(right[k],float)-np.asarray(left[k],float),draws)} for k in left}
        result.append(entry)
    return result

def geometry(units,rows,select):
    grid=[]; n=len(units)
    for policy in ('far','near','uniform','random','oracle','outside','full'):
        counts=[]; occupancy=np.zeros((8,8),int); dist=[]
        for u,r in zip(units,rows,strict=True):
            idx=select(policy,16,173 if policy=='far' else u['seed'])
            assert idx==sorted(set(idx)) and all(0<=i<64 for i in idx)
            if policy=='far': assert [int(i) for i in r['indices'].split()]==idx
            if policy in ('far','near','outside'): assert not CENTER.intersection(idx)
            counts.append(len(CENTER.intersection(idx)))
            for i in idx: occupancy[i//8,i%8]+=1
            dist.append(float(np.mean([min((i//8-j//8)**2+(i%8-j%8)**2 for j in CENTER)**.5 for i in idx])))
        grid.append({'policy':policy,'k':len(idx),'mean_center':float(np.mean(counts)),'min_center':min(counts),'max_center':max(counts),'unique_columns':int(np.count_nonzero(occupancy.sum(0))), 'mean_distance_to_center':float(np.mean(dist)),'occupancy_count':occupancy.tolist()})
    # Proposed spatial grid for future train/dev-only comparison. No scores or policy lock.
    grid2d=[8*r+c for r in (1,3,5,7) for c in (1,3,5,7)]
    assert len(grid2d)==16 and len(CENTER.intersection(grid2d))==4
    return grid,grid2d

def main():
    dirs,meta,units,rows=verify_inputs()
    draws=np.random.default_rng(173).integers(0,600,size=(10000,600))
    policies=paired_metrics(rows,draws)
    geometry_rows,grid2d=geometry(units,rows[0],extract_select())
    OUT.mkdir(parents=True,exist_ok=True)
    report={'scope':'post-hoc descriptive audit of existing v17/v27 matched test rows; NOT tuning, new inference or independent validation','source_hashes':{str(d/f):digest(d/f) for d in dirs for f in ('raw.csv','run.json')},'manifest_sha256':meta[0]['manifest_sha256'],'paired_rows':len(units),'bootstrap_draws':10000,'intervals':'unadjusted paired percentile bootstrap; exploratory','policies':policies,'geometry':geometry_rows,'candidate_spatial_uniform_2d':{'indices':grid2d,'center_count':4,'status':'unscored geometry specification only; future train/dev, no held-out selection'}}
    (OUT/'offline_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'policy_summary.csv').open('w',newline='') as fp:
        keys=['policy','n_pairs','cat_fixed','cat_broken','dog_fixed','dog_broken']+[f'{k}_{s}' for k in policies[0]['metrics'] for s in ('base','texture','delta','delta_lo','delta_hi')]
        w=csv.DictWriter(fp,fieldnames=keys);w.writeheader()
        for p in policies:
            row={k:p[k] for k in ('policy','n_pairs')}|p['transitions']
            for k,m in p['metrics'].items():
                row.update({f'{k}_{s}':m[s]['mean'] for s in ('base','texture','delta')});row[f'{k}_delta_lo']=m['delta']['lo'];row[f'{k}_delta_hi']=m['delta']['hi']
            w.writerow(row)
    for p in policies:
        print(p['policy'],*(f"{k}: {x['base']['mean']:.4f} -> {x['texture']['mean']:.4f}" for k,x in p['metrics'].items() if k in ('cat_recall','dog_recall','paired_evidence','midpoint')))
    print('verified signed rows:',2*len(units),'geometry policies:',len(geometry_rows))
if __name__=='__main__':main()
