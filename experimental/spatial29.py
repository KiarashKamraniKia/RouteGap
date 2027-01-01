"""RouteGap v29: fixed-budget, matched 2-D and exterior-only readouts on Train/Dev.
No test-set inference, no model updates, no policy lock. Run from project root.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, random, time
from importlib.metadata import version
from pathlib import Path
from filelock import FileLock
import numpy as np
import torch
from routegap import PLAN
from routegap.data import images, units, select
from routegap.model import Engine, pack
from routegap.provenance import digest, verify_model
from routegap.storage import atomic, commit_row, read_rows

OUT=Path('runs/v29')
CENTER={8*r+c for r in range(2,6) for c in range(2,6)}
POLICIES=('far','near','outside','legacy_uniform','random','spatial_uniform','spatial_exterior','full')
K=16
TRAIN_INDICES=tuple(range(0,320,2))
DEV_INDICES=tuple(range(80))
REFS={'train':Path('runs/random23/train_corrected.csv'),'dev':Path('runs/bias23/dev/raw.csv')}
REFERENCE_FIELDS={'far':'far','near':'near','outside':'outside','legacy_uniform':'uniform','random':'random','full':'full'}

def tile(i):return (i//8//2,i%8//2)
def phase(seed):return divmod(int(seed)%4,2)

def grids(seed):
    """One same-phase position in each 2x2 tile; exterior adds a distinct
    diagonal position in one of the three exterior tiles per quadrant.
    Same phase/tile selection for both images/backgrounds; no score dependence.
    """
    dr,dc=phase(seed)
    uniform=sorted(8*(2*r+dr)+2*c+dc for r in range(4) for c in range(4))
    ext=set(uniform)-CENTER
    rng=random.Random(int(seed)^0x29E57)
    for qr in range(2):
        for qc in range(2):
            options=[(r,c) for r in range(2*qr,2*qr+2) for c in range(2*qc,2*qc+2) if not (1<=r<=2 and 1<=c<=2)]
            r,c=rng.choice(options)
            ext.add(8*(2*r+1-dr)+2*c+1-dc)
    return uniform,sorted(ext)

def masks(seed):
    grid,exterior=grids(seed)
    values={'far':select('far',K,173),'near':select('near',K,173),'outside':select('outside',K,seed),'legacy_uniform':select('uniform',K,173),'random':select('random',K,seed),'spatial_uniform':grid,'spatial_exterior':exterior,'full':list(range(64))}
    assert tuple(values)==POLICIES
    for p,idx in values.items():
        assert idx==sorted(set(idx)) and all(0<=i<64 for i in idx)
        assert len(idx)==(64 if p=='full' else K)
    assert set(grid)&CENTER and len(set(grid)&CENTER)==4
    assert len(set(values['legacy_uniform'])&CENTER)==4
    assert len({tile(i) for i in grid})==16
    for p in ('far','near','outside','spatial_exterior'):assert not (set(values[p])&CENTER)
    assert len({tile(i) for i in exterior})==12
    assert sorted(sum((i//8//4,i%8//4)==(r,c) for i in exterior) for r in range(2) for c in range(2))==[4]*4
    assert set(grid)-CENTER<=set(exterior)
    return values

def read_many(net,z,policy_masks):
    """Batch equal-budget readouts without altering packed absolute positions."""
    n=len(z);ids=[];positions=[];states=[]
    for idx in policy_masks:
        a,b=pack(net.ids,net.token,idx)
        ids.append(a[None].expand(n,-1));positions.append(b[None].expand(n,-1));states.append(z[:,idx,:].contiguous())
    ids=torch.cat(ids);positions=torch.cat(positions);states=torch.cat(states)
    out=net.net(input_ids=ids,attention_mask=torch.ones_like(ids),position_ids=positions,image_hidden_states=states,use_cache=False)
    return out.logits[:,-1,net.answers].float().reshape(len(policy_masks),n,2)

def compute(net,u,verify_batch=False):
    plain=images(u,False);textured=images(u,True)
    # The same center contents and same exterior within each paired condition.
    assert torch.equal(plain[:2,:,128:384,128:384],textured[:2,:,128:384,128:384])
    x=torch.cat((plain[:2],textured[:2])); z=net.original(x); assert z.shape==(4,64,576)
    mask=masks(u['seed']); pruned=POLICIES[:-1]
    logits=read_many(net,z,[mask[p] for p in pruned]); full=net.read(z,mask['full'])
    results={p:logits[i] for i,p in enumerate(pruned)}|{'full':full}
    err=''
    if verify_batch:
        err=max((results[p]-net.read(z,mask[p])).abs().max().item() for p in pruned)
        assert err<=PLAN['tolerance'],err
        native=(full-net.native(x)).abs().max().item();assert native<=PLAN['tolerance'],native
        print('batch_vs_single_max_abs',err,'native_full_max_abs',native,flush=True)
    row={'id':u['id'],'split':u['split'],'cat':u['cat'],'dog':u['dog'],'seed':u['seed'],'phase':str(phase(u['seed'])),'batch_parity_max_abs_error':err}
    for p,idx in mask.items():
        row[p+'_indices']=' '.join(map(str,idx));row[p+'_center_count']=len(CENTER&set(idx))
        vals=(results[p][:,0]-results[p][:,1]).tolist();assert len(vals)==4 and np.isfinite(vals).all()
        for k,v in zip(('plain_cat','plain_dog','texture_cat','texture_dog'),vals,strict=True):row[f'{k}_{p}']=v
    return row

def load_refs(ordered,manifest_digest):
    devmeta=json.loads(REFS['dev'].with_name('run.json').read_text())
    trainmeta=json.loads(Path('runs/bias18/train/run.json').read_text())
    assert devmeta['manifest']==trainmeta['manifest']==manifest_digest
    refs={split:{r['id']:r for r in read_rows(path)} for split,path in REFS.items()}
    assert len(refs['train'])==320 and len(refs['dev'])==80
    for u in ordered:
        r=refs[u['split']][u['id']];assert all(r[k]==str(u[k]) for k in ('cat','dog','seed'))
    return refs

def reference_check(row,ref):
    errors=[]
    for p,k in REFERENCE_FIELDS.items():
        for label,side in (('cat','a'),('dog','b')):
            actual=float(row[f'plain_{label}_{p}']);expected=float(ref[f'{side}_{k}_orig'])
            errors.append(abs(actual-expected));assert (actual>0)==(expected>0),(row['id'],label,p,actual,expected)
    e=max(errors);assert e<=PLAN['tolerance'],(row['id'],e)
    return e

def prefix_check(rows,ordered):
    assert len(rows)<=len(ordered)
    for r,u in zip(rows,ordered):
        assert all(r[k]==str(u[k]) for k in ('id','split','cat','dog','seed'))
        for p,idx in masks(u['seed']).items():
            assert r[p+'_indices']==' '.join(map(str,idx))
            assert r[p+'_center_count']==str(len(CENTER&set(idx)))
        assert float(r['archived_plain_max_abs_error'])<=PLAN['tolerance']

def execute(a):
    verify_model()
    from validate import run
    dataset=run();torch.set_num_threads(a.threads);torch.manual_seed(173);np.random.seed(173);random.seed(173);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ordered=[units('train')[i] for i in TRAIN_INDICES]+[units('dev')[i] for i in DEV_INDICES]
    assert len(ordered)==240 and len({r['id'] for r in ordered})==240
    manifest_digest=digest(Path('assets/pets/clean.json'));refs=load_refs(ordered,manifest_digest)
    meta={'scope':'Exploratory fixed open-cell readout controls. 160 systematic Train pairs and all 80 Dev pairs, identical two backgrounds, no threshold tuning or selection; not independent test.','train_indices':list(TRAIN_INDICES),'dev_indices':list(DEV_INDICES),'model':PLAN['model'],'revision':PLAN['revision'],'prompt':PLAN['prompt'],'seed':173,'policies':list(POLICIES),'budget':K,'full_budget':64,'dataset_sha256':dataset,'manifest_sha256':manifest_digest,'reference_sha256':{str(p):digest(p) for p in REFS.values()},'code_sha256':{str(p):digest(p) for p in [Path(__file__),Path('routegap/data.py'),Path('routegap/model.py'),Path('routegap/storage.py')]},'packages':{l.split('==')[0]:version(l.split('==')[0]) for l in Path('requirements.txt').read_text().splitlines()},'python':platform.python_version(),'threads':a.threads}
    OUT.mkdir(parents=True,exist_ok=True)
    info=OUT/'run.json';raw=OUT/'raw.csv';payload=json.dumps(meta,indent=2)
    if info.exists():assert a.resume and info.read_text()==payload,'resume metadata mismatch'
    else:assert not raw.exists();atomic(info,payload)
    rows=read_rows(raw) if raw.exists() else [];prefix_check(rows,ordered)
    for r in rows:assert abs(reference_check(r,refs[r['split']][r['id']])-float(r['archived_plain_max_abs_error']))<=1e-8
    if len(rows)==len(ordered):print('Already complete',len(rows));return
    start=time.monotonic();net=Engine('cpu')
    with torch.inference_mode():
        for u in ordered[len(rows):]:
            if (a.max_minutes is not None and time.monotonic()-start>=60*a.max_minutes) or (OUT/'STOP').exists():break
            t=time.monotonic();row=compute(net,u,verify_batch=len(rows)==0);row['archived_plain_max_abs_error']=reference_check(row,refs[u['split']][u['id']]);row['sec']=time.monotonic()-t
            commit_row(raw,rows,row)
            state={'completed':len(rows),'planned':len(ordered),'train':sum(r['split']=='train' for r in rows),'dev':sum(r['split']=='dev' for r in rows),'last_id':row['id'],'last_row_seconds':row['sec'],'raw_sha256':digest(raw),'status':'complete' if len(rows)==len(ordered) else 'in_progress'}
            atomic(OUT/'progress.json',json.dumps(state,indent=2));print(f"{len(rows)}/{len(ordered)} {row['id']} {row['sec']:.2f}s parity={row['archived_plain_max_abs_error']:.6f}",flush=True)
    state={'completed':len(rows),'planned':len(ordered),'train':sum(r['split']=='train' for r in rows),'dev':sum(r['split']=='dev' for r in rows),'last_id':rows[-1]['id'] if rows else None,'raw_sha256':digest(raw) if rows else None,'status':'complete' if len(rows)==len(ordered) else 'bounded_stop'}
    atomic(OUT/'progress.json',json.dumps(state,indent=2));print(state,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4);p.add_argument('--resume',action='store_true');p.add_argument('--max-minutes',type=float);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'.writer.lock'),timeout=0):execute(a)
if __name__=='__main__':main()
