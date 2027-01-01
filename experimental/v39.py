"""Development only: binary projection and confidence-gated backward."""
import json, random, math
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import torch
from transformers import AutoProcessor
from filelock import FileLock
from routegap.model import pack
from experimental.v38 import vision, ALL, B, P, Engine, verify_model, digest, read_rows, commit_row, atomic

D=Path('runs/v39')
METHODS=('original','binary','gate','full')
THRESHOLD=math.log(19) # 95% conditional on the answer pair, uncalibrated
ARCHIVE=Path('runs/v37/raw.csv')

def read(net,z,idx):
    ids,pos=pack(net.ids,net.token,idx,False)
    h=net.core(input_ids=ids[None],attention_mask=torch.ones_like(ids[None]),
               position_ids=pos[None],image_hidden_states=z[:,idx,:].contiguous(),
               use_cache=False).last_hidden_state[0,-1]
    return net.binary @ h

def evaluate(net,proc,im,z,name,method):
    start=clock()
    q=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
    net.ids=proc(text=q,images=[im],return_tensors='pt').input_ids[0]
    def score(x,idx):
        v=net.read(x,idx)[0] if method=='original' else read(net,x,idx)
        return v[0]-v[1]
    with torch.set_grad_enabled(method!='full'):
        h=z.detach().requires_grad_(method!='full')
        margin=score(h,ALL)
        f=float(margin.detach())
        if method=='full' or (method=='gate' and abs(f)>=THRESHOLD):
            return f,f,'all',0.,clock()-start
        t=clock()
        g=torch.autograd.grad(margin,h)[0][0].numpy()
        b=clock()-t
    s=np.linalg.norm(g,axis=1)
    assert np.isfinite(s).all() and s.max()>0
    idx=sorted(np.argsort(-s,kind='stable')[:8].tolist())
    y=float(score(z,idx))
    return f,y,' '.join(map(str,idx)),b,clock()-start

@torch.no_grad()
def run():
    verify_model()
    torch.set_num_threads(4)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    meta=json.loads((B/'run.json').read_text())
    assert digest(B/'manifest.json')==meta['manifest_sha256']
    samples=json.loads((B/'manifest.json').read_text())
    old=read_rows(ARCHIVE)
    assert len(samples)==len(old)==100
    info=dict(code=digest(Path(__file__)),archive=digest(ARCHIVE),parent=digest(B/'run.json'),
              methods=METHODS,threshold=THRESHOLD,threads=4,seed=173,torch=torch.__version__,
              criterion='No observed BA drop vs original and lower mean latency on development')
    cfg=D/'run.json'
    payload=json.dumps(info,indent=2)
    if cfg.exists():assert cfg.read_text()==payload
    else:atomic(cfg,payload)
    path=D/'raw.csv'
    done=read_rows(path) if path.exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in samples[:len(done)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    net.answers=[proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    assert net.net.lm_head.bias is None
    net.binary=net.net.lm_head.weight[net.answers].contiguous()
    im,z=vision(net,samples[0]['id'])
    for m in METHODS:evaluate(net,proc,im,z,samples[0]['positive'],m)
    for r,a in list(zip(samples,old))[len(done):]:
        f=r['id']
        assert f==a['id'] and digest(P/f)==meta['image_sha256'][f]
        start=clock()
        im,z=vision(net,f)
        rec=dict(id=f,vision_s=clock()-start)
        rng=random.Random(173+r['image_id'])
        for side in ('positive','negative'):
            order=list(METHODS)
            rng.shuffle(order)
            rec[side+'_order']=' '.join(order)
            out={m:evaluate(net,proc,im,z,r[side],m) for m in order}
            k=side+'_8_gradient'
            assert out['original'][2]==a[k+'_indices'] and abs(out['original'][1]-float(a[k]))<.002
            for m in METHODS:
                full,y,idx,b,t=out[m]
                assert abs(full-float(a[side+'_full']))<.002 and math.isfinite(y)
                key=side+'_'+m
                rec.update({key:y,key+'_full':full,key+'_idx':idx,key+'_back':b,key+'_s':t})
        commit_row(path,done,rec)
        print(len(done),f,flush=True)

if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    with FileLock(str(D/'.writer.lock')):run()
