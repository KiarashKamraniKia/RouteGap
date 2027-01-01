"""Value-aware route diagnostic on the fixed COCO development pilot."""
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from filelock import FileLock
from experimental.route33b import (
    P, Engine, verify_model, digest, question, read_many, select_path,
    read_rows, commit_row, atomic, scale_route, LAYERS,
)
from experimental.v34 import excess

D = Path('runs/v35')
BASE = Path('runs/v33b')
PREV = Path('runs/v34')
SIDES = ('positive', 'negative')
BUDGETS = (8,16)
METHODS = ('qc','excess','shuffle_excess','value_raw','value_matched',
           'shuffle_value_0','shuffle_value_1','shuffle_value_2')
SHUFFLE_OFFSETS = (0,100003,200003)
OFF_DIAG = ~np.eye(64,dtype=bool)


def pool(w):
    return w.mean(0).reshape(8,4,8,4,8,4,8,4).mean((1,3)).sum((3,5)).reshape(64,64)


def route(a):
    for m in a.values():
        np.fill_diagonal(m,0)
    direct=a[11]
    indirect=direct@((a[3]+a[7])/2)
    return .5*scale_route(direct)+.5*scale_route(indirect)


def match_distribution(score, ref):
    """Same off-diagonal weight multiset as v34; order by value-based score."""
    out = np.zeros_like(ref)
    order = np.argsort(score[OFF_DIAG],kind='stable')
    vals = np.empty_like(ref[OFF_DIAG])
    vals[order] = np.sort(ref[OFF_DIAG])
    out[OFF_DIAG] = vals
    assert np.array_equal(np.sort(out.ravel()),np.sort(ref.ravel()))
    return out


def residual_edges(att, values):
    """A_ij * ||V_j - O_i|| within each attention head, before output projection."""
    out = att @ values
    dist = torch.cdist(out, values)
    return att * dist


def verify_math():
    v = torch.randn(2,5,4,generator=torch.Generator().manual_seed(173))
    a = torch.softmax(torch.randn(2,5,5,generator=torch.Generator().manual_seed(174)),dim=-1)
    original=a@v
    e=residual_edges(a,v)
    for j in range(5):
        keep=[i for i in range(5) if i!=j]
        removed=(a[:,:,keep] @ v[:,keep])/(1-a[:,:,j,None])
        predicted=e[:,:,j]/(1-a[:,:,j])
        assert torch.allclose(predicted,(removed-original).norm(dim=-1),atol=2e-6,rtol=2e-5)


def encode(net,x):
    a,b={},{}
    def hook(i):
        def record(mod,args,kwargs,result):
            w = result[1][0]
            assert w.shape[-2:]==(1024,1024)
            val = mod.v_proj(kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0])[0].reshape(1024,mod.num_heads,mod.head_dim).transpose(0,1)
            plain=pool(w)
            assert (plain.sum(1)-1).abs().max().item()<1e-4
            # Average head-wise norms, not norms of an averaged value vector.
            weighted=pool(residual_edges(w,val))
            a[i]=plain.cpu().numpy()
            b[i]=weighted.cpu().numpy()
        return record
    hooks=[net.vis.encoder.layers[i].self_attn.register_forward_hook(hook(i),with_kwargs=True) for i in LAYERS]
    try:
        z=net.original(x)
    finally:
        for h in hooks:h.remove()
    assert len(a)==len(b)==3 and z.shape==(1,64,576)
    plain,weighted=route(a),route(b)
    assert np.isfinite(plain).all() and np.isfinite(weighted).all()
    return z,plain,weighted


@torch.inference_mode()
def run():
    verify_model()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(173)
    verify_math()
    old=read_rows(PREV/'raw.csv')
    base=read_rows(BASE/'raw.csv')
    meta=json.loads((BASE/'run.json').read_text())
    samples=json.loads((BASE/'manifest.json').read_text())
    assert len(old)==len(base)==len(samples)==100
    assert digest(BASE/'manifest.json')==meta['manifest_sha256']
    assert json.loads((PREV/'run.json').read_text())['base']==digest(BASE/'raw.csv')
    info=dict(scope='fixed 100-image development pilot',code_sha256=digest(Path(__file__)),
              parent_sha256={str(f):digest(f) for f in (BASE/'manifest.json',BASE/'raw.csv',BASE/'run.json',PREV/'raw.csv',PREV/'run.json')},
              dependencies_sha256={str(Path(f)):digest(Path(f)) for f in ('experimental/route33b.py','experimental/v34.py','routegap/model.py','experimental/spatial29.py')},
              model_sha256=digest(Path('assets/model/model.safetensors')),
              packages={x:version(x) for x in ('torch','transformers','numpy','Pillow')},
              threads=4,seed=173,shuffles=list(SHUFFLE_OFFSETS),methods=list(METHODS),budgets=list(BUDGETS),lambda_route=.35)
    cfg=D/'run.json'
    if cfg.exists():assert json.loads(cfg.read_text())==info
    else:atomic(cfg,json.dumps(info,indent=2))
    path=D/'raw.csv'
    done=read_rows(path) if path.exists() else []
    assert [v['id'] for v in done]==[v['id'] for v in samples[:len(done)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    net.answers=[proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    for r,prev,orig in list(zip(samples,old,base))[len(done):]:
        f=r['id']
        assert f==prev['id']==orig['id'] and digest(P/f)==meta['image_sha256'][f]
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1
        z,plain,weighted=encode(net,x)
        a=excess(plain)
        b=excess(weighted)
        # Use signed above-mean scores to resolve clipped-zero ties.
        m=match_distribution(weighted-weighted.sum(axis=0,keepdims=True)/63,a)
        seed=r['image_id']+173
        permutations=[np.random.default_rng(seed+off).permutation(64) for off in SHUFFLE_OFFSETS]
        p=permutations[0]
        routes=dict(qc=a,excess=a,shuffle_excess=a[np.ix_(p,p)],value_raw=b,value_matched=m)
        routes.update({f'shuffle_value_{i}':m[np.ix_(p,p)] for i,p in enumerate(permutations)})
        assert tuple(routes)==METHODS
        rec=dict(id=f,source=orig['source'],max_error=0.,mean_attention_excess=float(a.mean()),
                 mean_value_excess=float(b.mean()),mean_matched=float(m.mean()))
        for side in SIDES:
            full,c,u=question(net,proc,im,z,r[side])
            rec['max_error']=max(rec['max_error'],abs(float(full[0]-full[1])-float(orig[side+'_full'])))
            for k in BUDGETS:
                masks={name:select_path(c*u[:,None],arr*u[:,None],u,k,'qc' if name=='qc' else 'rescue') for name,arr in routes.items()}
                v=read_many(net,z,[masks[n] for n in METHODS])[:,0,:]
                assert torch.isfinite(v).all()
                for i,name in enumerate(METHODS):
                    key=f'{side}_{k}_{name}'
                    idx=masks[name]
                    assert len(set(idx))==k and idx==sorted(idx)
                    rec[key+'_indices']=' '.join(map(str,idx))
                    rec[key]=float(v[i,0]-v[i,1])
                    if name in METHODS[:3]:
                        assert rec[key+'_indices']==prev[key+'_indices']
                        old_margin=float(prev[key])
                        assert (rec[key]>0)==(old_margin>0)
                        rec['max_error']=max(rec['max_error'],abs(rec[key]-old_margin))
        assert rec['max_error']<=.002
        commit_row(path,done,rec)
        print(f'{len(done)}/100 {f} replay={rec["max_error"]:.6g}',flush=True)


if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    with FileLock(str(D/'.writer.lock')):
        run()
