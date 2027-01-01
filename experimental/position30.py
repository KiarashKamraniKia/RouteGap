"""Matched 12-mask readout with original positions, using frozen v29 rows."""
from pathlib import Path
import json,torch
from filelock import FileLock
from experimental.spatial29 import read_many,images,Engine,units,verify_model,digest
from routegap.storage import read_rows,commit_row,atomic
from validate import run

D=Path('runs/v30')
M={f'g{r}{c}':[i for i in range(64) if i//8%2==r and i%2==c] for r in range(2) for c in range(2)}
for axis in 'vh':
    for k in range(4):
        M[axis+str(k)]=[i for i in range(64) if (i if axis=='v' else i//8)%4==k]
assert len(set(map(tuple,M.values())))==12
for idx in M.values():
    assert len(idx)==16 and sum(2<=i//8<=5 and 2<=i%8<=5 for i in idx)==4

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    verify_model()
    dataset=run()
    ref=Path('runs/v29/raw.csv')
    assert digest(ref)=='fdf6b0d9b4c47f5a00e0c9562da2f84d409ae9f633b440e8c656288877b4e19e'
    old=read_rows(ref)
    data=units('train')[::2]+units('dev')
    meta=json.dumps(dict(masks=M,dataset=dataset,reference=digest(ref),code=digest(Path(__file__)),torch=torch.__version__,threads=4),indent=2)
    info=D/'run.json'
    if info.exists():assert info.read_text()==meta
    else:atomic(info,meta)
    raw=D/'raw.csv'
    rows=read_rows(raw) if raw.exists() else []
    assert [r['id'] for r in rows]==[u['id'] for u in data[:len(rows)]]
    net=Engine('cpu')
    for j,(u,a) in enumerate(zip(data,old,strict=True)):
        assert all(str(u[k])==a[k] for k in ('id','cat','dog','seed'))
        if j<len(rows):continue
        x=torch.cat([images(u,b)[:2] for b in (False,True)])
        z=net.original(x)
        scores=dict(zip(M,read_many(net,z,list(M.values()))))
        scores['full']=net.read(z,list(range(64)))
        row=dict(id=u['id'],split=u['split'])
        if not j:
            assert max((scores[k]-net.read(z,v)).abs().max().item() for k,v in M.items())<.002
            assert (scores['full']-net.native(x)).abs().max()<.002
        err=0.
        for p,y in scores.items():
            assert torch.isfinite(y).all()
            for label,m in zip(('plain_cat','plain_dog','texture_cat','texture_dog'),(y[:,0]-y[:,1]).tolist()):
                row[label+'_'+p]=m
                src={'v0':'legacy_uniform','full':'full','g%d%d'%divmod(u['seed']%4,2):'spatial_uniform'}.get(p)
                if src:
                    prev=float(a[label+'_'+src])
                    err=max(err,abs(prev-m))
                    assert err<=.002 and (prev>0)==(m>0)
        row['error']=err
        commit_row(raw,rows,row)
        print(j+1,u['id'],err,flush=True)

if __name__=='__main__':
    D.mkdir(exist_ok=True)
    with FileLock(str(D/'writer.lock'),timeout=0):main()
