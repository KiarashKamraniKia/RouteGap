"""Fixed-budget, image-disjoint gradient distillation evaluation."""
from filelock import FileLock
from experimental.distill40 import (D,B,P,setup,model,teacher,features,augment,top,read,ALL,
    prompt,image,encode_attention,digest,read_rows,torch,random,json,clock,Path,SIDES,N)
from routegap.storage import commit_row
METHODS=('full','teacher','base','route','shuffle')

def evaluate(net,p,im,z,R,name,m,models,perm):
    t=clock()
    prompt(net,p,im,name)
    if m=='full':
        idx=ALL
    elif m=='teacher':
        idx=top(teacher(net,z))
    else:
        assert not torch.is_grad_enabled()
        x=features(net,p,z,name)
        if m!='base':
            x=augment(x,R if m=='route' else R[perm][:,perm])
        s=models['base' if m=='base' else 'route'](x).flatten()
        assert torch.isfinite(s).all() and not s.requires_grad
        idx=top(s)
    sel=clock()-t
    v=read(net,z,idx)
    margin=float(v[0]-v[1])
    return margin,idx,sel,clock()-t

@torch.no_grad()
def run():
    net,p=setup()
    weights=json.loads((D/'weights.json').read_text())
    models={}
    for k,w in weights.items():
        m=model(len(w['0.weight'][0]))
        m.load_state_dict({a:torch.tensor(b) for a,b in w.items()})
        models[k]=m.eval().requires_grad_(False)
    rows=json.loads((D/'manifest.json').read_text())
    assert len(rows)==len(set(r['id'] for r in rows))==100
    assert sorted(r['positive'] for r in rows)==sorted(r['negative'] for r in rows)
    train=json.loads((B/'run.json').read_text())['image_sha256']
    held=json.loads(Path('runs/v38/run.json').read_text())['images']
    pilot={'000000'+s+'.jpg':digest(P/('000000'+s+'.jpg')) for s in
           '000776 001268 001353 001503 001993 002157 002431 002592'.split()}
    prev={**train,**held,**pilot}
    hashes={r['id']:digest(P/r['id']) for r in rows}
    assert len(prev)==208 and not set(prev)&set(hashes)
    assert len(set(hashes.values()))==100 and not set(prev.values())&set(hashes.values())
    files=[D/'weights.json',D/'manifest.json',B/'manifest.json',Path('runs/v39/raw.csv'),
           *[Path('experimental')/(n+'.py') for n in ['sample40','distill40','v40','route33b','v39']]]
    cfg=json.dumps(dict(sha256={str(f):digest(f) for f in files},images=hashes,methods=METHODS,
                 criterion='BA >= teacher and mean total time < Full',layers=N,k=8,seed=173,
                 threads=4,torch=torch.__version__),indent=2)
    if (D/'run.json').exists():assert (D/'run.json').read_text()==cfg
    else:(D/'run.json').write_text(cfg)
    path=D/'raw.csv'
    done=read_rows(path) if path.exists() else []
    assert [r['id'] for r in done]==[r['id'] for r in rows[:len(done)]]
    warm=json.loads((B/'manifest.json').read_text())[0]
    im,x=image(warm['id'])
    z,R=encode_attention(net,x)
    for m in METHODS:evaluate(net,p,im,z,torch.tensor(R).float(),warm['positive'],m,models,torch.arange(63,-1,-1))
    for r in rows[len(done):]:
        f=r['id']
        rng=random.Random(173+r['image_id'])
        rec=dict(id=f)
        order=['plain','routes']
        rng.shuffle(order)
        rec['vision_first']=order[0]
        for mode in order:
            start=clock()
            im,x=image(f)
            if mode=='plain':z=net.original(x)
            else:
                zr,mat=encode_attention(net,x)
                R=torch.tensor(mat).float()
            rec[mode]=clock()-start
        assert torch.equal(z,zr)
        perm=torch.tensor(rng.sample(range(64),64))
        for side in SIDES:
            order=list(METHODS)
            rng.shuffle(order)
            rec[side+'_order']=' '.join(order)
            out={m:evaluate(net,p,im,z,R,r[side],m,models,perm) for m in order}
            for m in METHODS:
                y,idx,sel,t=out[m]
                key=side+'_'+m
                rec.update({key:y,key+'_idx':' '.join(map(str,idx)),key+'_sel':sel,key+'_s':t})
        commit_row(path,done,rec)
        print(len(done),f,flush=True)
if __name__=='__main__':
    with FileLock(str(D/'.writer.lock')):run()
