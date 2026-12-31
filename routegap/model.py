"""Directed, query-specific source K/V replay in a frozen Idefics3."""
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from transformers import AutoProcessor,Idefics3ForConditionalGeneration
from PIL import Image
from . import PLAN
from .data import groups

CELLS=('11','10','01','00')

def heads(x,n):
    return x.view(x.shape[0],x.shape[1],n,-1).transpose(1,2)

def attention(att,x,g,gates,mode):
    # x has two images for each cell in gates and one shared reference at the end.
    if mode not in ('cut','replay') or not gates or any(cell not in CELLS for cell in gates):
        raise ValueError("Invalid attention intervention")
    if x.ndim!=3 or x.shape[0]!=2*len(gates)+1 or g.shape!=(x.shape[1],):
        raise ValueError("Gate batch or patch layout mismatch")
    q,k,v=[heads(fn(x),att.num_heads) for fn in (att.q_proj,att.k_proj,att.v_proj)]
    source=g==0
    out=torch.empty_like(q)
    for i,cell in enumerate(gates):
        b=slice(2*i,2*i+2)
        deny=((g==1)&(cell[0]=='0'))|((g==2)&(cell[1]=='0'))
        if cell=='11':
            out[b]=sdpa(q[b],k[b],v[b])
        elif mode=='cut':
            mask=~(deny[:,None]&source[None,:])
            out[b]=sdpa(q[b],k[b],v[b],attn_mask=mask)
        elif mode=='replay':
            # Recompute softmax with reference K, keeping the same number of keys.
            for blocked in (False,True):
                rows=deny if blocked else ~deny
                kk,vv=k[b],v[b]
                if blocked:
                    kk=torch.where(source[None,None,:,None],k[-1:],kk)
                    vv=torch.where(source[None,None,:,None],v[-1:],vv)
                out[b,:,rows,:]=sdpa(q[b,:,rows,:],kk,vv)
        else:raise ValueError(mode)
    out[-1:]=sdpa(q[-1:],k[-1:],v[-1:])
    return att.out_proj(out.transpose(1,2).reshape_as(x))

def pack(ids,token,idx,compact=False):
    if idx!=sorted(set(idx)) or not idx or idx[0]<0 or idx[-1]>63:
        raise ValueError('bad readout')
    slots=(ids==token).nonzero(as_tuple=True)[0]
    if len(slots)!=64:raise ValueError('Expected one 64-token image')
    keep=ids!=token;keep[slots[idx]]=True
    pos=torch.where(keep)[0]
    return ids[keep],torch.arange(len(pos),device=ids.device) if compact else pos

class Engine:
    def __init__(self,device='cpu',reverse=False):
        self.device=torch.device(device)
        self.net=Idefics3ForConditionalGeneration.from_pretrained('assets/model',attn_implementation='eager',
                  torch_dtype=torch.float32,local_files_only=True).eval().to(device).requires_grad_(False)
        self.core=self.net.model;self.vis=self.core.vision_model;self.token=self.net.config.image_token_id
        p=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
        p.image_processor.do_image_splitting=False;p.image_processor.do_resize=False
        q=p.apply_chat_template([dict(role='user',content=[dict(type='image'),
              dict(type='text',text=PLAN['reverse' if reverse else 'prompt'])])],add_generation_prompt=True)
        self.ids=p(text=q,images=[Image.new('RGB',(512,512),'gray')],return_tensors='pt').input_ids[0].to(device)
        opts=[p.tokenizer.encode(s,add_special_tokens=False) for s in (' cat',' dog')]
        if opts!=[[2644],[2767]] or (self.ids==self.token).sum()!=64:raise ValueError('Tokenizer mismatch')
        self.answers=[o[0] for o in opts]
    def encode(self,x,idx,mode='replay',cells=CELLS,window=(0,12)):
        if x.shape!=(3,3,512,512) or len(self.vis.encoder.layers)!=12 or not 0<=window[0]<window[1]<=12:
            raise ValueError("Invalid vision geometry, depth or intervention window")
        g=groups(idx,x.device)
        state=self.vis.embeddings(x,torch.ones((3,32,32),device=x.device,dtype=torch.bool))
        h=torch.cat([state[:2]]*len(cells)+[state[-1:]])
        for i,layer in enumerate(self.vis.encoder.layers):
            gates=cells if window[0]<=i<window[1] else ('11',)*len(cells)
            h=h+attention(layer.self_attn,layer.layer_norm1(h),g,gates,mode)
            h=h+layer.mlp(layer.layer_norm2(h))
        return self.core.connector(self.vis.post_layernorm(h))
    def read(self,z,idx,compact=False):
        if z.ndim!=3 or z.shape[1:]!=(64,576):raise ValueError('Invalid connector shape')
        ids,pos=pack(self.ids,self.token,idx,compact)
        ids=ids[None].expand(len(z),-1);pos=pos[None].expand_as(ids)
        out=self.net(input_ids=ids,attention_mask=torch.ones_like(ids),position_ids=pos,
                     image_hidden_states=z[:,idx,:].contiguous(),use_cache=False)
        return out.logits[:,-1,self.answers].float()
    def native(self,x):
        return self.net(input_ids=self.ids[None].expand(len(x),-1),
                        attention_mask=torch.ones((len(x),len(self.ids)),device=x.device,dtype=torch.long),
                        pixel_values=x[:,None],use_cache=False).logits[:,-1,self.answers].float()
    def original(self,x):
        return self.core.connector(self.vis(x).last_hidden_state)
