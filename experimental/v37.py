"""Fixed, annotation-free v37 development comparison."""
import json, time, random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from filelock import FileLock
from experimental.route33b import (verify_model, Engine, P, digest, atomic, read_rows,
    commit_row, encode_attention, question, select_path, read_many, norm)

D=Path('runs/v37')
B=Path('runs/v33b')
METHODS=('qc','gradient','qc_grad','directional','shuffled','random')

def selections(c,u,g,z,r,seed,k):
    def coverage(w):
        return select_path(c*w[:,None],r,w,k,'qc')
    def hybrid(score):
        return coverage((u+.5+.5*norm(score))/2)
    magnitude=np.linalg.norm(g,axis=1)
    # Compare each intact feature to a weighted mixture of its sources.
    delta=z-(r/r.sum(axis=1,keepdims=True).clip(min=1e-9))@z
    score=np.abs((g*delta).sum(axis=1))
    assert np.isfinite(score).all() and magnitude.max()>0
    return [coverage(u), sorted(np.argsort(-magnitude,kind='stable')[:k].tolist()),
            hybrid(magnitude),hybrid(score),hybrid(np.random.default_rng(seed).permutation(score)),
            sorted(random.Random(seed).sample(range(64),k))]

@torch.no_grad()
def run():
    verify_model()
    torch.set_num_threads(4)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    meta=json.loads((B/'run.json').read_text())
    assert digest(B/'manifest.json')==meta['manifest_sha256']
    samples=json.loads((B/'manifest.json').read_text())
    old=read_rows(B/'raw.csv')
    assert len(samples)==len(old)==100
    cfg=D/'run.json'
    payload=json.dumps(dict(code=digest(Path(__file__)),parent=digest(B/'raw.csv'),
        manifest=meta['manifest_sha256'],model=meta['model_sha256'],methods=METHODS,
        dependencies={f:digest(Path(f)) for f in ['experimental/route33b.py','experimental/spatial29.py','routegap/model.py']},
        seed=173,threads=4,budgets=[8,16],hybrid_weight=.5),indent=2)
    if cfg.exists():assert cfg.read_text()==payload
    else:atomic(cfg,payload)
    path=D/'raw.csv'
    rows=read_rows(path) if path.exists() else []
    assert [r['id'] for r in rows]==[r['id'] for r in samples[:len(rows)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    net.answers=[proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    for a,b in list(zip(samples,old))[len(rows):]:
        f=a['id']
        assert f==b['id'] and digest(P/f)==meta['image_sha256'][f]
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1
        z,r=encode_attention(net,x)
        rec=dict(id=f,error=0.)
        for side in ('positive','negative'):
            full,c,u=question(net,proc,im,z,a[side])
            rec[side+'_full']=float(full[0]-full[1])
            t=time.perf_counter()
            with torch.enable_grad():
                h=z.detach().requires_grad_(True)
                y=net.read(h,list(range(64)))[0]
                t1=time.perf_counter()
                g=torch.autograd.grad(y[0]-y[1],h)[0][0].numpy()
            rec[side+'_backward_s']=time.perf_counter()-t1
            rec[side+'_forward_s']=t1-t
            rec['error']=max(rec['error'],float((full-y).abs().max()),abs(rec[side+'_full']-float(b[side+'_full'])))
            for k in (8,16):
                masks=selections(c,u,g,z[0].numpy(),r,173+a['image_id'],k)
                logits=read_many(net,z,masks)[:,0,:]
                assert torch.isfinite(logits).all()
                for m,idx,val in zip(METHODS,masks,logits,strict=True):
                    key=f'{side}_{k}_{m}'
                    assert len(set(idx))==k and idx==sorted(idx)
                    rec[key]=float(val[0]-val[1])
                    rec[key+'_indices']=' '.join(map(str,idx))
                    if m in ('qc','random'):
                        assert rec[key+'_indices']==b[key+'_indices']
                        assert (rec[key]>0)==(float(b[key])>0)
                        rec['error']=max(rec['error'],abs(rec[key]-float(b[key])))
        assert rec['error']<.002
        commit_row(path,rows,rec)
        print(len(rows),f,rec['error'],flush=True)

if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    with FileLock(str(D/'.writer.lock')):run()
