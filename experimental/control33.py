from experimental.coco33 import sample,P,D,Image,np
from routegap import model
from routegap.storage import commit_row
from routegap.provenance import verify_model
from transformers import AutoProcessor
import random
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
    raw=D/'controls.csv'
    assert not raw.exists()
    rows=[]
    for f,name,aid,src,k,m in sample():
        im=Image.open(P/f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        q=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=f'Is there at least one {name} in this image? Answer yes or no.')])],add_generation_prompt=True)
        net.ids=proc(text=q,images=[im],return_tensors='pt').input_ids[0]
        a=np.array(im);b=a.copy();b[m]=127
        x=torch.from_numpy(np.stack([a,b,b])).permute(0,3,1,2).float()/127.5-1
        z=net.original(x[:2])
        r=dict(id=f,target=name)
        for key,ids in [('full',list(range(64))),('exterior',[i for i in range(64) if i not in src]),('random',sorted(random.Random(173+int(f[:-4])).sample(range(64),16))),('kept',k)]:
            y=net.read(z,ids)
            assert torch.isfinite(y).all()
            r[key+'_indices']=str(ids)
            r[key+'_count']=len(ids)
            r[key+'_overlap']=len(set(ids)&set(src))
            r[key+'_orig'],r[key+'_masked']=(y[:,0]-y[:,1]).tolist()
        commit_row(raw,rows,r)
if __name__=='__main__':main()
