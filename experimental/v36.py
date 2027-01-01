"""Object and matched-sham route replay; fixed development subset."""
import json,random
from pathlib import Path
from importlib.metadata import version
from unittest.mock import patch
import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from PIL import Image
from transformers import AutoProcessor
from pycocotools import mask
from filelock import FileLock
from routegap import model
from experimental.v35 import encode
from experimental.route33b import (P, Engine, question, verify_model, digest,
                                    read_rows, commit_row, atomic)

BASE=Path('runs/v33b')
D=Path('runs/v36')
N=40
K=8
SEED=173
# Original, target 10/01/00, target masked reference, sham 01, sham masked reference.
BRANCHES=('11','10','01','00','target_ref','sham01','sham_ref')

def cells(m):
    return np.flatnonzero(m.reshape(8,64,8,64).any((1,3))).tolist()

def shifted(m,dy,dx):
    a=np.roll(m,(dy,dx),(0,1))
    ys,xs=np.where(m)
    if ys.min()+dy<0 or ys.max()+dy>=512 or xs.min()+dx<0 or xs.max()+dx>=512:
        return None
    return a

def prepare():
    base=json.loads((BASE/'manifest.json').read_text())
    data=json.loads((P/'annotations/instances_val2017.json').read_text())
    anns={a['id']:a for a in data['annotations']}
    ims={i['id']:i for i in data['images']}
    by={}
    for a in anns.values():by.setdefault(a['image_id'],[]).append(a)
    def decode(a):
        im=ims[a['image_id']]
        m=mask.decode(mask.merge(mask.frPyObjects(a['segmentation'],im['height'],im['width'])))
        return np.array(Image.fromarray(m).resize((512,512),Image.Resampling.NEAREST),bool)
    order=base.copy(); random.Random(SEED).shuffle(order)
    chosen=[]
    for r in order:
        target=decode(anns[r['ann']])
        src=cells(target)
        assert src==r['source']
        occ=np.zeros_like(target)
        for a in by[r['image_id']]:
            if a['id']!=r['ann']:occ|=decode(a)
        candidates=[]
        for dy in range(-448,449,64):
            for dx in range(-448,449,64):
                if dx==dy==0:continue
                sham=shifted(target,dy,dx)
                if sham is None:continue
                sc=cells(sham)
                if len(sc)!=len(src) or set(sc)&set(src):continue
                candidates.append((int((sham&occ).sum()),abs(dy)+abs(dx),dy,dx,sc))
        if not candidates:continue
        overlap,_,dy,dx,sc=min(candidates)
        spare=sorted(set(range(64))-set(src)-set(sc))
        k=sorted(random.Random(SEED+r['image_id']).sample(spare,K))
        chosen.append((dict(id=r['id'],positive=r['positive'],negative=r['negative'],image_id=r['image_id'],
                            source=src,sham=sc,kept=k,shift=[dy,dx],pixels=int(target.sum()),sham_other_annotated_pixels=overlap),
                       target,shifted(target,dy,dx)))
        if len(chosen)==N:break
    assert len(chosen)==N
    return chosen

def group(source,keep,device):
    g=torch.full((64,),2,dtype=torch.long,device=device);g[source]=0;g[keep]=1
    return g.reshape(8,8).repeat_interleave(4,0).repeat_interleave(4,1).flatten()

def replay(net,x,src,sham,keep):
    # Each reference branch is independently propagated. Replacing source K/V
    # only for the designated receiving rows matches the original RouteGap gate.
    g=group(src,keep,x.device); gs=group(sham,keep,x.device)
    h=net.vis.embeddings(x,torch.ones((3,32,32),device=x.device,dtype=torch.bool))[[0,0,0,0,1,0,2]]
    for layer in net.vis.encoder.layers:
        att=layer.self_attn
        inp=layer.layer_norm1(h)
        q,k,v=[model.heads(fn(inp),att.num_heads) for fn in (att.q_proj,att.k_proj,att.v_proj)]
        out=torch.empty_like(q)
        for i in (0,4,6):out[i:i+1]=sdpa(q[i:i+1],k[i:i+1],v[i:i+1])
        for i,gate,groups,ref in ((1,'10',g,4),(2,'01',g,4),(3,'00',g,4),(5,'01',gs,6)):
            source=groups==0
            deny=((groups==1)&(gate[0]=='0'))|((groups==2)&(gate[1]=='0'))
            for blocked in (False,True):
                recv=deny if blocked else ~deny
                kk,vv=k[i:i+1],v[i:i+1]
                if blocked:
                    kk=torch.where(source[None,None,:,None],k[ref:ref+1],kk)
                    vv=torch.where(source[None,None,:,None],v[ref:ref+1],vv)
                out[i:i+1,:,recv,:]=sdpa(q[i:i+1,:,recv,:],kk,vv)
        h=h+att.out_proj(out.transpose(1,2).reshape_as(h))
        h=h+layer.mlp(layer.layer_norm2(h))
    return net.core.connector(net.vis.post_layernorm(h))

def set_question(net,proc,im,z,name):
    return question(net,proc,im,z,name)

def margin(net,z,keep):
    y=net.read(z,keep)
    return y[:,0]-y[:,1]

def gradient(net,z,keep):
    with torch.enable_grad():
        a=z.detach().clone().requires_grad_(True)
        y=margin(net,a,keep)[0]
        grad=torch.autograd.grad(y,a)[0]
    return grad[0,keep].detach()

def individual(net,z,branch,keep):
    # Replace one retained connector state at a time with its blocked version,
    # while keeping all other states and original position IDs fixed.
    a=z[0:1].repeat(len(keep),1,1)
    for i,j in enumerate(keep):a[i,j]=z[branch,j]
    return (margin(net,z[0:1],keep)[0]-margin(net,a,keep)).numpy()

def distances(k,src):
    return np.array([1/(1+min(((i//8-j//8)**2+(i%8-j%8)**2)**.5 for j in src)) for i in k])

@torch.no_grad()
def run():
    verify_model();torch.set_num_threads(4);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
    meta=json.loads((BASE/'run.json').read_text())
    assert digest(BASE/'manifest.json')==meta['manifest_sha256']
    assert digest(P/'annotations/instances_val2017.json')==meta['annotation_sha256']
    chosen=prepare()
    samples=[r for r,_,_ in chosen]
    payload=json.dumps(samples,indent=2)
    man=D/'manifest.json'
    if man.exists():assert man.read_text()==payload
    else:atomic(man,payload)
    info=dict(scope='40-image subset of 100-image development pilot, same-size translated sham',
              seed=SEED,k=K,branches=BRANCHES,threads=4,manifest_sha256=digest(man),
              parent_sha256=digest(BASE/'run.json'),annotation_sha256=meta['annotation_sha256'],
              model_sha256=digest(Path('assets/model/model.safetensors')),
              code_sha256={f:digest(Path(f)) for f in ('experimental/v36.py','experimental/v35.py','experimental/route33b.py','routegap/model.py')},
              packages={x:version(x) for x in ('torch','transformers','numpy','Pillow')})
    cfg=D/'run.json';payload=json.dumps(info,indent=2)
    if cfg.exists():assert cfg.read_text()==payload
    else:atomic(cfg,payload)
    path=D/'raw.csv';done=read_rows(path) if path.exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in samples[:len(done)]]
    net=Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    net.answers=[proc.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    for r,t,s in chosen[len(done):]:
        f=r['id'];assert digest(P/f)==meta['image_sha256'][f]
        keep=r['kept'];src=r['source'];sham=r['sham']
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        a=np.array(im);b=a.copy();c=a.copy();b[t]=127;c[s]=127
        assert int(t.sum())==int(s.sum()) and not (t&s).any()
        x=torch.from_numpy(np.stack([a,b,c])).permute(0,3,1,2).float()/127.5-1
        orig,att,val=encode(net,x[:1])
        z=replay(net,x,src,sham,keep)
        assert torch.isfinite(z).all()
        # Both original and reference features should match normal encoding.
        ref=net.original(x[1:])
        e=max((z[0]-orig[0]).abs().max().item(),(z[[4,6]]-ref).abs().max().item())
        # When both source outgoing routes are replayed, exterior features
        # must match the reference: same pixels outside source, same source K/V.
        ext=sorted(set(range(64))-set(src))
        zero=(z[3,ext]-z[4,ext]).abs().max().item()
        assert max(e,zero)<.002,(e,zero)
        legacy=''
        if not done:
            g=group(src,keep,x.device)
            with patch.object(model,'groups',lambda *_:g):
                old=net.encode(x[[0,1,1]],keep)
            legacy=(z[:4]-old[[0,2,4,6]]).abs().max().item()
            assert legacy<.002,legacy
        rec=dict(id=f,target=r['positive'],negative=r['negative'],parity_error=e,zero_error=zero,legacy_error=legacy)
        for side in ('positive','negative'):
            _,cos,u=set_question(net,proc,im,orig,r[side])
            margins=margin(net,z,keep).numpy()
            grad=gradient(net,z[:1],keep)
            gn=grad.norm(dim=-1).numpy()
            for name,v in zip(BRANCHES,margins):rec[f'{side}_{name}']=float(v)
            for name,branch,source in [('target',2,src),('sham',5,sham)]:
                delta=z[0,keep]-z[branch,keep]
                effect=individual(net,z,branch,keep)
                a_score=att[np.ix_(keep,source)].mean(1)
                v_score=val[np.ix_(keep,source)].mean(1)
                arrays=dict(attention=a_score,value=v_score,similarity=cos[np.ix_(keep,source)].mean(1),
                            distance=distances(keep,source),query_utility=u[keep],
                            grad_norm=gn,value_query=v_score*u[keep],
                            value_grad=v_score*gn,feature_delta=delta.norm(dim=-1).numpy(),
                            directional=(grad*delta).sum(-1).numpy(),effect=effect)
                for metric,vs in arrays.items():
                    assert np.isfinite(vs).all()
                    rec[f'{side}_{name}_{metric}']=json.dumps(vs.tolist(),separators=(',',':'))
        commit_row(path,done,rec)
        print(f'{len(done)}/{N} {f} parity={e:.4g} zero={zero:.4g}',flush=True)

if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    with FileLock(str(D/'.writer.lock')):run()
