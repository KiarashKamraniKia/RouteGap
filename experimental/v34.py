"""Matched v34 development diagnostic. Only change the route matrix."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from filelock import FileLock
from experimental.route33b import (P, Engine, verify_model, digest, encode_attention,
    question, make_masks, read_many, select_path, read_rows, commit_row)

D=Path('runs/v34')
BASE=Path('runs/v33b')
SIDES=('positive','negative')
METHODS=('qc','route_rescue','shuffle_rescue','excess','shuffle_excess')


def excess(r):
    # Remove the mean reception of each source across other carriers.
    return np.maximum(0, r-r.sum(axis=0,keepdims=True)/63)


@torch.inference_mode()
def run():
    verify_model()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(173)
    orig=read_rows(BASE/'raw.csv')
    meta=json.loads((BASE/'run.json').read_text())
    samples=json.loads((BASE/'manifest.json').read_text())
    assert len(orig)==len(samples)==100
    assert digest(BASE/'manifest.json')==meta['manifest_sha256']
    for f,h in meta['code_sha256'].items():
        assert digest(Path('experimental/route33b.py') if f.endswith('/route33b.py') else Path(f))==h
    info=dict(code=digest(Path(__file__)),base=digest(BASE/'raw.csv'),threads=4,seed=173)
    cfg=D/'run.json'
    if cfg.exists():assert json.loads(cfg.read_text())==info
    else:cfg.write_text(json.dumps(info,indent=2))
    path=D/'raw.csv'
    done=read_rows(path) if path.exists() else []
    assert [v['id'] for v in done]==[v['id'] for v in orig[:len(done)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    net.answers=[proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    for r,base in list(zip(samples,orig))[len(done):]:
        f=r['id']
        assert f==base['id'] and digest(P/f)==meta['image_sha256'][f]
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1
        z,route=encode_attention(net,x)
        a=excess(route)
        seed=r['image_id']+173
        p=np.random.default_rng(seed).permutation(64)
        rec=dict(id=f,source=base['source'],max_error=0.)
        for side in SIDES:
            full,c,u=question(net,proc,im,z,r[side])
            rec['max_error']=max(rec['max_error'],abs(float(full[0]-full[1])-float(base[side+'_full'])))
            for k in (8,16):
                masks=make_masks(c,route,u,seed,k)
                for m,arr in [('excess',a),('shuffle_excess',a[np.ix_(p,p)])]:
                    masks[m]=select_path(c*u[:,None],arr*u[:,None],u,k,'rescue')
                v=read_many(net,z,[masks[m] for m in METHODS])[:,0,:]
                assert torch.isfinite(v).all()
                for i,m in enumerate(METHODS):
                    key=f'{side}_{k}_{m}'
                    idx=masks[m]
                    assert len(set(idx))==k and idx==sorted(idx)
                    rec[key+'_indices']=' '.join(map(str,idx))
                    rec[key]=float(v[i,0]-v[i,1])
                    if m in METHODS[:3]:
                        assert rec[key+'_indices']==base[key+'_indices']
                        old=float(base[key])
                        assert (rec[key]>0)==(old>0)
                        rec['max_error']=max(rec['max_error'],abs(rec[key]-old))
                        rec[key]=old
        assert rec['max_error']<=.002
        commit_row(path,done,rec)
        print(len(done),f,flush=True)


if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    with FileLock(str(D/'.writer.lock')):
        run()
