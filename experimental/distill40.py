"""Generate soft teacher supervision and fit tiny token regressors."""
import json,random
from pathlib import Path
from time import perf_counter as clock
import torch
from torch import nn
import numpy as np
from PIL import Image
from transformers import AutoProcessor
from experimental.route33b import Engine,encode_attention,verify_model,digest,P,read_rows
from experimental.v39 import ALL,read,B
D=Path('runs/v40')
SIDES=('positive','negative')
N=6

def setup():
    verify_model()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(173)
    net=Engine()
    p=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    p.image_processor.do_resize=p.image_processor.do_image_splitting=False
    net.answers=[p.tokenizer.encode(w,add_special_tokens=False)[0] for w in (' yes',' no')]
    net.binary=net.net.lm_head.weight[net.answers].contiguous()
    return net,p

def prompt(net,p,im,name):
    q=p.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
    net.ids=p(text=q,images=[im],return_tensors='pt').input_ids[0]

def image(f):
    with Image.open(P/f) as img:
        im=img.convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
    return im,torch.from_numpy(np.array(im)).permute(2,0,1)[None].float()/127.5-1

def top(s):
    return sorted(torch.argsort(s,descending=True,stable=True)[:8].tolist())

def teacher(net,z):
    with torch.enable_grad():
        h=z.detach().requires_grad_(True)
        v=read(net,h,ALL)
        return torch.autograd.grad(v[0]-v[1],h)[0][0].norm(dim=-1)

def standard(x):
    return (x-x.mean(0))/x.std(0).clamp_min(1e-6)

def features(net,p,z,name):
    assert not torch.is_grad_enabled()
    ids=net.ids
    vis=(ids==net.token).nonzero().flatten()
    word=p.tokenizer.encode(' '+name,add_special_tokens=False)
    starts=(ids.unfold(0,len(word),1)==torch.tensor(word)).all(1).nonzero().flatten()
    assert len(starts)==1 and starts[0]>vis[-1]
    a=torch.arange(len(word))+starts[0]
    cfg=net.core.text_model.config
    depth=cfg.num_hidden_layers
    assert depth==30
    try:
        cfg.num_hidden_layers=N
        out=net.core(input_ids=ids[None],attention_mask=torch.ones_like(ids[None]),
                     image_hidden_states=z,use_cache=False,output_hidden_states=True,output_attentions=True)
    finally:
        cfg.num_hidden_layers=depth
    assert len(out.attentions)==N
    att=torch.stack(out.attentions)[:,0,:,:, :].index_select(-1,vis).clamp_min(1e-30).log()
    x=[att[:,:,a,:].mean(2).flatten(0,1).T,att[:,:,-1,:].flatten(0,1).T,z[0].norm(dim=1,keepdim=True)]
    for h in out.hidden_states:
        v=nn.functional.normalize(h[0],dim=-1)
        x.append((v[vis]@v[a].T).amax(1,keepdim=True))
    return standard(torch.cat(x,1))

def augment(x,r):
    return torch.cat([x,standard((r/r.sum(1,keepdim=True).clamp_min(1e-8))@x)],1)

def model(d):
    return nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,1))

def fit(x,y):
    torch.manual_seed(173)
    m=model(x.shape[-1])
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    with torch.enable_grad():
        for epoch in range(20):
            for batch in torch.randperm(len(x)).split(16):
                loss=(m(x[batch]).squeeze(-1)-y[batch]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    return m.eval().requires_grad_(False)

@torch.no_grad()
def train():
    net,p=setup()
    meta=json.loads((B/'run.json').read_text())
    rows=json.loads((B/'manifest.json').read_text())
    old=read_rows(Path('runs/v39/raw.csv'))
    assert len(old)==len(rows)==100 and digest(B/'manifest.json')==meta['manifest_sha256']
    start=clock()
    xs=[]; ys=[]; rs=[]
    for i,(r,o) in enumerate(zip(rows,old)):
        f=r['id']
        assert f==o['id'] and digest(P/f)==meta['image_sha256'][f]
        cache=D/(f+'.pt')
        if not cache.exists():
            im,x=image(f)
            z,R=encode_attention(net,x)
            data=[]
            for side in SIDES:
                prompt(net,p,im,r[side])
                s=teacher(net,z)
                assert ' '.join(map(str,top(s)))==o[side+'_binary_idx']
                data.append((features(net,p,z,r[side]),s))
            torch.save((digest(Path(__file__)),torch.from_numpy(R).float(),data),cache)
        sha,R,data=torch.load(cache,weights_only=True)
        assert sha==digest(Path(__file__))
        for u,s in data:
            xs.append(u); rs.append(augment(u,R)); ys.append(standard(s.clamp_min(1e-12).log()))
        print(i+1,f,flush=True)
    mid=clock()
    models={k:fit(torch.stack(v),torch.stack(ys)).state_dict() for k,v in [('base',xs),('route',rs)]}
    payload={k:{a:b.tolist() for a,b in m.items()} for k,m in models.items()}
    (D/'weights.json').write_text(json.dumps(payload,separators=(',',':')))
    print('generation and fit seconds (excluding setup)',mid-start,clock()-mid)
if __name__=='__main__':train()
