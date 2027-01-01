from experimental.coco33 import sample,P,D,Image,np
from routegap import model
from routegap.storage import commit_row
from routegap.provenance import verify_model
from transformers import AutoProcessor
from unittest.mock import patch
import torch

@torch.inference_mode()
def main():
    verify_model()
    torch.set_num_threads(4)
    net=model.Engine()
    proc=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    proc.image_processor.do_resize=proc.image_processor.do_image_splitting=False
    ans=[proc.tokenizer.encode(s,add_special_tokens=False) for s in (' yes',' no')]
    assert all(len(a)==1 for a in ans)
    net.answers=[a[0] for a in ans]
    D.mkdir(exist_ok=True)
    raw=D/'raw.csv'
    assert not raw.exists()
    rows=[]
    for f,name,aid,src,k,m in sample():
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        q=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
        net.ids=proc(text=q,images=[im],return_tensors='pt').input_ids[0]
        a=np.array(im);b=a.copy();b[m]=127
        x=torch.from_numpy(np.stack([a,b,b])).permute(0,3,1,2).float()/127.5-1
        g=torch.full((64,),2,dtype=torch.long);g[src]=0;g[k]=1
        g=g.reshape(8,8).repeat_interleave(4,0).repeat_interleave(4,1).flatten()
        with patch.object(model,'groups',lambda *_:g):z=net.encode(x,k)
        y=net.read(z[:-1],k)
        full=net.native(x[:2])
        err=max((net.read(net.original(x[:2]),k)-y[:2]).abs().max().item(),(y[6]-y[7]).abs().max().item())
        assert err<=.002 and torch.isfinite(y).all() and torch.isfinite(full).all()
        r=dict(id=f,target=name,ann=aid,source=str(src),kept=str(k),err=err)
        for label,v in zip(('full',*model.CELLS),[full,*y.chunk(4)]):
            u,w=(v[:,0]-v[:,1]).tolist()
            r['orig_'+label]=u;r['masked_'+label]=w;r['d'+label]=(u-w)/2
        r['I']=r['d11']-r['d10']-r['d01']+r['d00']
        commit_row(raw,rows,r);print(name,r['I'],flush=True)
if __name__=='__main__':main()
