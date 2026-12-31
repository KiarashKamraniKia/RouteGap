"""Run the paired experiment. One durable row per independent unit."""
import argparse,csv,hashlib,json,platform,time,random,os
from pathlib import Path
from importlib.metadata import version
from filelock import FileLock
from routegap.storage import writable, atomic, resume_rows, commit_row
import numpy as np
import torch,transformers
from routegap import PLAN as P
from routegap.data import select,images,units
from routegap.model import Engine,CELLS

def margin(t):
    return (t[:,0]-t[:,1]).tolist()

def compute(net,r,a,verify):
    idx=select(a.policy,a.k,r['seed'] if a.policy=='outside' else P['seed'])
    x=images(r,a.texture).to(net.device)
    if a.neutral:x[2,:,128:384,128:384]=0.0
    t=time.perf_counter()
    z=net.encode(x,idx,a.mode,window={'all':(0,12),'early':(0,6),'late':(6,12)}[a.window])
    sc=net.read(z[:-1],idx,a.compact)
    full=net.read(z[:2],list(range(64)))
    row={'id':r['id'],'cat':r.get('cat',''),'dog':r.get('dog',''),'k':len(idx),
         'indices':' '.join(map(str,idx)),'full_len':len(net.ids),'kept_len':len(net.ids)-64+len(idx)}
    if verify:
        nat=net.native(x[:2]); base=net.original(x[:2])
        err=(nat-full).abs().max().item()
        errk=(net.read(base,idx,a.compact)-sc[:2]).abs().max().item()
        row.update(native_err=err,pruned_err=errk)
        if max(err,errk)>P['tolerance']:raise RuntimeError(f'Native mismatch {err} {errk}')
    else:row.update(native_err='',pruned_err='')
    zero=(sc[6]-sc[7]).abs().max().item()
    if a.window=='all' and zero>P['tolerance']:raise RuntimeError(f'Closed control failed {zero}')
    row.update(null_err=zero)
    for i, cell in enumerate(CELLS):
        for image, logits in zip(("a","b"), sc[2*i:2*i+2].tolist()):
            for candidate, value in zip(("cat","dog"), logits):
                row[f"logit_{image}_{cell}_{candidate}"] = value
    scores={g:margin(sc[2*i:2*i+2]) for i,g in enumerate(CELLS)}
    scores['full']=margin(full)
    for pol in ('near','uniform','random','oracle','outside'):
        keep=select(pol,a.k,r['seed'])
        scores[pol]=margin(net.read(z[:2],keep,a.compact))
    scores['blank']=margin(net.read(z[-1:].expand(2,-1,-1),idx,a.compact))
    ood=r['split']=='ood'
    for name,(u,v) in scores.items():
        row['a_'+name]=u;row['b_'+name]=v
        row['d_'+name]=((1 if 'cat' in r else -1)*(u-v) if ood else (u-v)/2)
    row['interaction']=row['d_11']-row['d_10']-row['d_01']+row['d_00']
    row['sec']=time.perf_counter()-t
    if not all(np.isfinite(v) for v in row.values() if isinstance(v,float)):raise ValueError('nonfinite')
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=P['n'],default='pilot');ap.add_argument('--device',default='cpu')
    ap.add_argument('--k',type=int,choices=[8,16,20],default=16)
    ap.add_argument('--policy',choices=['near','far','outside'],default='far')
    ap.add_argument('--mode',choices=['cut','replay'],default='replay')
    ap.add_argument('--window',choices=['all','early','late'],default='all')
    for key in ['compact','reverse','texture','neutral','resume']:ap.add_argument('--'+key,action='store_true')
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--out')
    a=ap.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(P['seed']);random.seed(P['seed']);np.random.seed(P['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    if a.threads < 1:
        ap.error("--threads must be positive")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    folder=writable(a.out or 'runs/'+a.split);folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(folder/'.writer.lock'), timeout=0):
        execute(a,folder)

def execute(a, folder):
    from validate import run
    from routegap.provenance import verify_model
    verify_model()
    dataset_digest = run()
    code = sorted(Path('routegap').glob('*.py')) + [Path(n) for n in ('run_pilot.py','validate.py','prepare.py')]
    meta={'schema':2, 'code_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
          'packages':{line.split('==')[0]:version(line.split('==')[0]) for line in Path('requirements.txt').read_text().splitlines() if line.strip()},
          'dataset_sha256':dataset_digest, 'args':{k:v for k,v in vars(a).items() if k!='resume'},'config':P,
          'python':platform.python_version(),'torch':str(torch.__version__),'transformers':transformers.__version__,
          'device':torch.cuda.get_device_name() if a.device.startswith('cuda') else platform.machine(),
          'manifest_sha256':hashlib.sha256((Path('assets/pets') / ('splits.json' if a.split in ('pilot','smoke') else 'clean.json')).read_bytes()).hexdigest()}
    units_to_run=units(a.split)
    rows=resume_rows(folder,meta,units_to_run,a.resume)
    if a.split in ('train','dev','test','ood'):
        from routegap.stats import require_pilot,evaluate
        require_pilot(folder.parent/'pilot')
    if len(rows)==len(units_to_run):
        print('Complete', len(rows))
        return
    try:
        net=Engine(a.device,a.reverse)
        with torch.inference_mode():
            for unit in units_to_run[len(rows):]:
                row=compute(net,unit,a,True)
                commit_row(folder/'raw.csv',rows,row)
                print(json.dumps({key:row[key] for key in ('id','sec','native_err','pruned_err','null_err')}),flush=True)
    except Exception as exc:
        atomic(folder/'last_failure.json',json.dumps({'next_index':len(rows),'error':repr(exc)}))
        raise
    print('Rows',len(rows),folder/'raw.csv')
if __name__=='__main__':main()
