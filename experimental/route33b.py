"""Exploratory COCO pilot: query-conditioned coverage and residual route coverage.

This is a SmolVLM adaptation of QCPruner's objective, not its official code.
Full contextual scores are computed before pruning connector output, so the
pilot tests predictive quality, not an end-to-end inference speedup.
No ground-truth masks or category lists are used by the selectors.
"""
import argparse
import json
import random
import time
from pathlib import Path
from importlib.metadata import version
from filelock import FileLock
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from routegap.model import Engine
from routegap.provenance import digest, verify_model
from routegap.storage import atomic, commit_row, read_rows
from experimental.spatial29 import read_many, grids
from experimental.sample33b import OUT, P

BUDGETS = 8,16
METHODS = 'random','uniform','relevance','visual','qc','route_add','route_rescue','shuffle_rescue'
LAMBDA = .35
LAYERS = (3,7,11)
DECODER = 4
FLOOR = .5

def norm(x):
    return (x-x.min())/max(float(x.max()-x.min()),1e-6)

def scale_route(a):
    a = a.copy()
    np.fill_diagonal(a,0)
    return np.clip(a/max(float(np.quantile(a,.98)),1e-9),0,1)

def select_path(c,r,u,k,mode):
    """Rows = candidate carriers, columns = original source/target tokens."""
    cov = np.zeros(len(u))
    flow = np.zeros(len(u))
    selected = []
    for _ in range(k):
        nc = np.maximum(cov,c)
        nr = np.maximum(flow,r)
        if mode == 'qc':
            objectives = nc @ u
        elif mode == 'add':
            objectives = ((1-LAMBDA)*nc+LAMBDA*nr) @ u
        elif mode == 'rescue':
            objectives = (nc+LAMBDA*(1-nc)*nr) @ u
        else:
            raise ValueError(mode)
        objectives[selected] = -np.inf
        i = int(np.argmax(objectives))
        selected.append(i)
        cov,flow = nc[i],nr[i]
    return sorted(selected)

def make_masks(c, r, u, seed, k):
    # Shared static baselines for both labels. Uniform samples spatially
    # balanced columns: four rows by two columns at K=8, 4x4 at K=16.
    rng = random.Random(seed)
    uniform = grids(seed)[0]
    if k==8:
        phase=(seed//4)%2
        uniform=[i for i in uniform if (i//8//2+i%8//2)%2==phase]
    p = np.random.default_rng(seed).permutation(64)
    w = c*u[:,None]
    a = r*u[:,None]
    idx = {
        'random':sorted(rng.sample(range(64),k)),
        'uniform':uniform,
        'relevance':sorted(np.argsort(-u,kind='stable')[:k].tolist()),
        'visual':select_path(c,r,np.ones(64),k,'qc'),
        'qc':select_path(w,a,u,k,'qc'),
        'route_add':select_path(w,a,u,k,'add'),
        'route_rescue':select_path(w,a,u,k,'rescue'),
        'shuffle_rescue':select_path(w,r[np.ix_(p,p)]*u[:,None],u,k,'rescue')
    }
    assert tuple(idx)==METHODS
    assert all(x==sorted(set(x)) and len(x)==k and min(x)>=0 and max(x)<64 for x in idx.values())
    return idx

def verify_selector():
    # Identity routes duplicate perfect feature coverage. With lambda=0
    # the rescue objective reduces to the adapted QC objective.
    rng=np.random.default_rng(42)
    c=rng.random((64,64));u=.5+.5*rng.random(64);r=rng.random((64,64))
    np.fill_diagonal(c,1)
    z=np.zeros_like(r)
    a=c*u[:,None]
    for k in BUDGETS:
        assert select_path(a,z,u,k,'qc')==select_path(a,z,u,k,'rescue')
        make_masks(c,r,u,173,k)

def encode_attention(net,x):
    a={}
    def hook(i):
        def record(mod,args,out):
            w=out[1]
            assert w is not None and w.shape[-2:]==(1024,1024)
            # Average receiving patch cells, sum sending patch cells.
            m=w[0].mean(0).reshape(8,4,8,4,8,4,8,4).mean((1,3)).sum((3,5)).reshape(64,64)
            assert (m.sum(1)-1).abs().max().item()<1e-4
            a[i]=m.cpu().numpy()
        return record
    hooks=[net.vis.encoder.layers[i].self_attn.register_forward_hook(hook(i)) for i in LAYERS]
    try:
        z=net.original(x)
    finally:
        for h in hooks:h.remove()
    assert len(a)==len(LAYERS) and z.shape==(1,64,576)
    for m in a.values():np.fill_diagonal(m,0)
    # Directional transport proxy: earlier carrier followed by later carrier.
    # Off-diagonal at both steps excludes trivial same-cell hops.
    direct=a[11]
    indirect=direct @ ((a[3]+a[7])/2)
    route=.5*scale_route(direct)+.5*scale_route(indirect)
    assert np.isfinite(route).all()
    return z,route

def question(net,proc,im,z,name):
    q=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
    ids=proc(text=q,images=[im],return_tensors='pt').input_ids[0]
    net.ids=ids
    visual=(ids==net.token).nonzero(as_tuple=True)[0]
    assert len(visual)==64
    word=proc.tokenizer.encode(' '+name,add_special_tokens=False)
    anchors=[i for i in range(len(ids)-len(word)+1) if ids[i:i+len(word)].tolist()==word]
    assert len(anchors)==1 and anchors[0]>visual[-1], (name,word,anchors)
    a=torch.arange(anchors[0],anchors[0]+len(word))
    out=net.net(input_ids=ids[None],attention_mask=torch.ones_like(ids[None]),
                image_hidden_states=z,use_cache=False,output_hidden_states=True,output_attentions=True)
    h=out.hidden_states[DECODER+1][0].float()
    v=torch.nn.functional.normalize(h[visual],dim=-1)
    t=torch.nn.functional.normalize(h[a],dim=-1)
    sim=(v@t.T).amax(1).numpy()
    # Mean log attention over heads; differs from raw Q/K alignment by
    # an anchor-specific additive constant. Normalize per anchor before max.
    logp=out.attentions[DECODER][0][:,a][:,:,visual].float().clamp_min(1e-30).log().mean(0).numpy()
    align=np.max(np.stack([norm(row) for row in logp]),axis=0)
    u=FLOOR+(1-FLOOR)*norm((norm(sim)+norm(align))/2)
    c=(v@v.T).clamp(0,1).numpy()
    np.fill_diagonal(c,1)
    return out.logits[0,-1,net.answers].float(),c,u

@torch.inference_mode()
def run(args):
    verify_model()
    verify_selector()
    torch.set_num_threads(args.threads)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    rows=json.loads((OUT/'manifest.json').read_text())
    assert len(rows)==100
    raw=OUT/'raw.csv'
    info=OUT/'run.json'
    # Verify every file is fixed before selection, including annotations used
    # solely for evaluation and selecting positive/negative questions.
    hashes={r['id']:digest(P/r['id']) for r in rows}
    metadata=dict(scope='100-image custom COCO validation pilot; no official VQA scores',
        seed=173,budgets=BUDGETS,methods=METHODS,route_lambda=LAMBDA,vision_layers=LAYERS,
        decoder_layer=DECODER,utility_floor=FLOOR,threads=args.threads,full_scoring_pass=True,
        manifest_sha256=digest(OUT/'manifest.json'),annotation_sha256=digest(P/'annotations/instances_val2017.json'),
        image_sha256=hashes,model_sha256=digest(Path('assets/model/model.safetensors')),
        code_sha256={str(x):digest(x) for x in [Path(__file__),Path('experimental/sample33b.py'),Path('routegap/model.py'),Path('experimental/spatial29.py')]},
        packages={x:version(x) for x in ('torch','transformers','numpy','Pillow')})
    payload=json.dumps(metadata,indent=2)
    if info.exists():assert info.read_text()==payload
    else:atomic(info,payload)
    records=read_rows(raw) if raw.exists() else []
    assert [r['id'] for r in records]==[r['id'] for r in rows[:len(records)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    ans=[proc.tokenizer.encode(s,add_special_tokens=False) for s in (' yes',' no')]
    assert all(len(a)==1 for a in ans)
    net.answers=[a[0] for a in ans]
    for r in rows[len(records):]:
        t=time.perf_counter()
        im=Image.open(P/r['id']).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1
        z,route=encode_attention(net,x)
        enc=time.perf_counter()-t
        record={k:r[k] for k in ('id','positive','negative','ann')}
        record['source']=' '.join(map(str,r['source']))
        record['encode_s']=enc
        for side in ('positive','negative'):
            t0=time.perf_counter()
            full,c,u=question(net,proc,im,z,r[side])
            record[side+'_full']=float(full[0]-full[1])
            record[side+'_scoring_s']=time.perf_counter()-t0
            if not records:
                e=(full-net.read(z,list(range(64)))[0]).abs().max().item()
                en=(full-net.native(x)[0]).abs().max().item()
                assert max(e,en)<=.002,(e,en)
                record[side+'_full_parity']=max(e,en)
            else:record[side+'_full_parity']=''
            for k in BUDGETS:
                t0=time.perf_counter()
                masks=make_masks(c,route,u,int(r['image_id'])+173,k)
                record[f'{side}_{k}_selector_all_s']=time.perf_counter()-t0
                t0=time.perf_counter()
                v=read_many(net,z,[masks[m] for m in METHODS])[:,0,:]
                record[f'{side}_{k}_batch_s']=time.perf_counter()-t0
                assert torch.isfinite(v).all()
                e=''
                if not records:
                    e=max(float((v[i]-net.read(z,masks[m])[0]).abs().max()) for i,m in enumerate(METHODS))
                    assert e<=.002,e
                record[f'{side}_{k}_parity']=e
                for i,m in enumerate(METHODS):
                    record[f'{side}_{k}_{m}']=float(v[i,0]-v[i,1])
                    record[f'{side}_{k}_{m}_indices']=' '.join(map(str,masks[m]))
        record['total_s']=time.perf_counter()-t
        commit_row(raw,records,record)
        print(f'{len(records)}/100 {r["id"]} {record["total_s"]:.2f}s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    with FileLock(str(OUT/'.writer.lock')):
        run(a)
