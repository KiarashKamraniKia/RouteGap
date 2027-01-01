"""Matched post-connector feature and decoder position interventions."""
import json,torch
from pathlib import Path
from filelock import FileLock
from experimental.position30 import M,units,images,Engine,verify_model,digest,run
from routegap.model import pack
from routegap.storage import read_rows,commit_row,atomic

D=Path('runs/v31')
A,B=M['g00'],M['g01']
cases={'aa':(A,A,False),'ab':(A,B,False),'ba':(B,A,False),'bb':(B,B,False),
       'ac':(A,A,True),'bc':(B,B,True),'ar':(A[::-1],A,False),'br':(B[::-1],B,False)}

def batch(net,z):
    ids=[];pos=[];states=[]
    for src,dest,compact in cases.values():
        i,p=pack(net.ids,net.token,dest,compact)
        ids.append(i.expand(len(z),-1));pos.append(p.expand(len(z),-1))
        states.append(z[:,src,:])
    i=torch.cat(ids)
    out=net.net(input_ids=i,attention_mask=torch.ones_like(i),position_ids=torch.cat(pos),
                image_hidden_states=torch.cat(states),use_cache=False)
    return dict(zip(cases,out.logits[:,-1,net.answers].reshape(len(cases),len(z),2)))

@torch.inference_mode()
def main():
    torch.set_num_threads(4);torch.manual_seed(173);torch.use_deterministic_algorithms(True)
    verify_model()
    ref=Path('runs/v30/raw.csv')
    assert digest(ref)=='2c41ceb277512a412c181e5ecf8ca78599484756e90db148743369e8f4efc6c1'
    meta=json.dumps(dict(dataset=run(),reference=digest(ref),cases=cases,code=digest(Path(__file__)),torch=torch.__version__,threads=4),indent=2)
    info=D/'run.json'
    if info.exists():assert info.read_text()==meta
    else:atomic(info,meta)
    data=units('train')[::2]+units('dev')
    raw=D/'raw.csv'
    rows=read_rows(raw) if raw.exists() else []
    assert [r['id'] for r in rows]==[u['id'] for u in data[:len(rows)]]
    net=Engine('cpu',reverse=True)
    rev=net.ids
    del net
    net=Engine('cpu')
    orig=net.ids
    for j,(u,old) in enumerate(zip(data,read_rows(ref),strict=True)):
        assert u['id']==old['id']
        if j<len(rows):continue
        x=torch.cat([images(u,b)[:2] for b in (False,True)])
        z=net.original(x)
        row=dict(id=u['id'],split=u['split'])
        err=0.
        for order,ids in [('orig',orig),('rev',rev)]:
            net.ids=ids
            scores=batch(net,z)
            if j==0:
                for k,(src,dest,c) in cases.items():
                    v=z.clone();v[:,dest,:]=z[:,src,:]
                    assert (net.read(v,dest,c)-scores[k]).abs().max()<.002
            for k,y in scores.items():
                assert torch.isfinite(y).all()
                for label,m in zip(('plain_cat','plain_dog','texture_cat','texture_dog'),(y[:,0]-y[:,1]).tolist()):
                    row[f'{order}_{label}_{k}']=m
                    if order=='orig' and k in ('aa','bb'):
                        val=float(old[label+('_g00' if k=='aa' else '_g01')])
                        err=max(err,abs(m-val))
                        assert err<=.002 and (m>0)==(val>0)
        row['error']=err
        commit_row(raw,rows,row)
        print(j+1,u['id'],err,flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    with FileLock(str(D/'writer.lock'),timeout=0):main()
