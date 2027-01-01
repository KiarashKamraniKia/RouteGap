"""Held-out replication with measured shared and method-specific costs."""
from pathlib import Path
import json, random
from time import perf_counter as clock
from filelock import FileLock
from transformers import AutoProcessor
import torch
import numpy as np
from PIL import Image
from experimental.route33b import (P, Engine, question, select_path, verify_model,
                                    digest, read_rows, commit_row, atomic)

D=Path('runs/v38')
B=Path('runs/v33b')
METHODS=('full','qc','gradient')
ALL=list(range(64))

def vision(net,f):
    with Image.open(P/f) as image:
        im=image.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
    x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1
    return im,net.original(x)

def evaluate(net,proc,im,z,name,m):
    if m=='qc':
        full,c,u=question(net,proc,im,z,name)
        idx=select_path(c*u[:,None],np.zeros_like(c),u,8,'qc')
    else:
        q=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
        net.ids=proc(text=q,images=[im],return_tensors='pt').input_ids[0]
        if m=='full':
            full=net.read(z,ALL)[0]
            return full,full,ALL,0.
        with torch.enable_grad():
            h=z.detach().requires_grad_(True)
            full=net.read(h,ALL)[0]
            start=clock()
            g=torch.autograd.grad(full[0]-full[1],h)[0][0].numpy()
            backward=clock()-start
        score=np.linalg.norm(g,axis=1)
        assert np.isfinite(score).all() and score.max()>0
        idx=sorted(np.argsort(-score,kind='stable')[:8].tolist())
    assert len(set(idx))==8
    return net.read(z,idx)[0],full,idx,backward if m=='gradient' else 0.

@torch.no_grad()
def run():
    verify_model()
    torch.set_num_threads(4)
    torch.manual_seed(173)
    torch.use_deterministic_algorithms(True)
    samples=json.loads((D/'manifest.json').read_text())
    meta=json.loads((B/'run.json').read_text())
    assert digest(P/'annotations/instances_val2017.json')==meta['annotation_sha256']
    hashes={r['id']:digest(P/r['id']) for r in samples}
    assert len(samples)==len(hashes)==len(set(hashes.values()))==100
    assert not set(hashes)&set(meta['image_sha256'])
    assert not set(hashes.values())&set(meta['image_sha256'].values())
    pilot=['000000'+i+'.jpg' for i in '000776 001268 001353 001503 001993 002157 002431 002592'.split()]
    assert not set(hashes)&set(pilot)
    assert sorted(r['positive'] for r in samples)==sorted(r['negative'] for r in samples)
    info=dict(code=digest(Path(__file__)),sampler=digest(Path('experimental/sample38.py')),
              manifest=digest(D/'manifest.json'),parent=digest(B/'run.json'),images=hashes,
              methods=METHODS,seed=173,threads=4,k=8,primary='gradient minus qc BA',
              rule='positive paired 95% lower bound for replication support',
              timing='shared vision once per image plus standalone decoder paths per question')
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
    old=read_rows(Path('runs/v37/raw.csv'))[0]
    im,z=vision(net,old['id'])
    for m in METHODS:
        y,_,idx,_=evaluate(net,proc,im,z,old['positive'] if 'positive' in old else json.loads((B/'manifest.json').read_text())[0]['positive'],m)
        key='positive_'+('full' if m=='full' else '8_'+m)
        assert abs(float(y[0]-y[1])-float(old[key]))<.002
        if m!='full':assert ' '.join(map(str,idx))==old[key+'_indices']
    for r in samples[len(done):]:
        f=r['id']
        start=clock()
        im,z=vision(net,f)
        rec=dict(id=f,vision_s=clock()-start,error=0.)
        rng=random.Random(173+r['image_id'])
        for side in ('positive','negative'):
            order=list(METHODS)
            rng.shuffle(order)
            out={}
            for m in order:
                start=clock()
                val,full,idx,back=evaluate(net,proc,im,z,r[side],m)
                out[m]=(val,full,idx,back,clock()-start)
            rec[side+'_order']=' '.join(order)
            for m in METHODS:
                val,full,idx,back,elapsed=out[m]
                assert torch.isfinite(val).all() and torch.isfinite(full).all()
                rec['error']=max(rec['error'],float((full-out['full'][0]).abs().max()))
                key=side+'_'+m
                rec[key]=float(val[0]-val[1])
                rec[key+'_s']=elapsed
                if m!='full':rec[key+'_indices']=' '.join(map(str,idx))
                if m=='gradient':rec[side+'_backward_s']=back
        assert rec['error']<.002
        commit_row(path,done,rec)
        print(len(done),f,flush=True)

if __name__=='__main__':
    with FileLock(str(D/'.writer.lock')):run()
