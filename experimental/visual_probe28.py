"""v28 small train-only diagnostic; no selection or test-set inference. Run from project root."""
from __future__ import annotations
import argparse, hashlib, json, platform, os
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor
from filelock import FileLock
from routegap import PLAN
from routegap.data import images, select, groups, units, check
from routegap.model import Engine, pack
from routegap.provenance import verify_model, digest
from routegap.storage import atomic, read_rows, commit_row

OUT=Path('runs/v28/live')
SAMPLE=tuple(range(0,320,40))
LAYERS=(0,5,11)
VARIANTS=(('fit',False),('fit',True),('contain',False),('contain',True))

def geometry(net,x):
    processor=AutoProcessor.from_pretrained('assets/model',local_files_only=True)
    processor.image_processor.do_resize=False
    processor.image_processor.do_image_splitting=False
    imgs=[Image.fromarray(torch.round((t+1)*127.5).byte().permute(1,2,0).numpy()) for t in x]
    pixels=processor.image_processor(images=[[im] for im in imgs],return_tensors='pt').pixel_values
    if pixels.ndim==5: assert pixels.shape[1]==1;pixels=pixels[:,0]
    assert pixels.shape==x.shape
    error=(pixels-x).abs().max().item();assert error<1e-6,error
    # Marker labels through the real connector's patch shuffle.
    labels=torch.arange(1024,dtype=torch.float32).reshape(1,1024,1)
    shuffled=net.core.connector.pixel_shuffle(labels,4).reshape(64,16).long()
    for i in range(64):
        r,c=divmod(i,8);expected={32*(4*r+dr)+4*c+dc for dr in range(4) for dc in range(4)}
        assert set(shuffled[i].tolist())==expected,i
    idx=select('far',16,173);g=groups(idx)
    for i in range(64):
        expected=0 if 2<=i//8<6 and 2<=i%8<6 else (1 if i in idx else 2)
        assert (g[shuffled[i]]==expected).all(),i
    # The actual patch-position table receives exactly row-major IDs for a valid square.
    ids=[]
    hook=net.vis.embeddings.position_embedding.register_forward_pre_hook(lambda mod,args:ids.append(args[0].detach().cpu()))
    try:
        patches=((0,0),(7,7),(8,8),(23,23),(24,24),(31,31))
        inp=torch.zeros((2,3,512,512));
        for r,c in patches: inp[1,:,16*r:16*(r+1),16*c:16*(c+1)]=0.5
        embed=net.vis.embeddings(inp,torch.ones((2,32,32),dtype=torch.bool))
    finally: hook.remove()
    assert torch.equal(ids[0],torch.arange(1024)[None].expand(2,-1))
    changed=set(torch.where((embed[0]-embed[1]).abs().amax(-1)>1e-6)[0].tolist())
    assert changed=={32*r+c for r,c in patches},changed
    packed,pos=pack(net.ids,net.token,idx)
    imslots=(net.ids==net.token).nonzero(as_tuple=True)[0]; assert torch.equal(pos[packed==net.token],imslots[idx]);assert len(packed)==len(net.ids)-48
    return {'normalization_max_abs_error':error,'pixel_values_shape':list(x.shape),'patch_ids_checked':1024,'patch_impulses_checked':len(patches),'connector_blocks_checked':64,'group_counts':torch.bincount(g).tolist(),'prompt_slots':int(len(imslots)),'full_text_length':len(net.ids),'far_text_length':len(packed),'default_processor_resize_and_split_disabled':True}

def variant(u,crop,texture):
    orig=images(u,texture)
    if crop=='fit':return orig
    x=orig.clone()
    for i,label in enumerate(('cat','dog')):
        with Image.open(f"assets/pets/images/{u[label]}.jpg") as p:
            image=ImageOps.contain(p.convert('RGB'),(256,256),method=Image.Resampling.BICUBIC)
            tile=Image.new('RGB',(256,256),(127,127,127));tile.paste(image,((256-image.width)//2,(256-image.height)//2))
        x[i,:,128:384,128:384]=torch.from_numpy(np.asarray(tile).copy()).permute(2,0,1).float()/127.5-1
    check(x);return x

def read(net,x):
    idx=select('far',16,173);g=groups(idx); attn={}; hooks=[]
    for layer in LAYERS:
        def hook(mod,args,out,layer=layer):
            weights=out[1];assert weights is not None and weights.shape[-2:]==(1024,1024)
            # Mean attention probability toward center keys from retained exterior queries.
            # Descriptive only; not the causal route intervention.
            assert torch.isfinite(weights).all()
            attn[layer]=weights[:,:,g==1,:][:,:,:,g==0].sum(-1).mean((1,2)).cpu().tolist()
        hooks.append(net.vis.encoder.layers[layer].self_attn.register_forward_hook(hook))
    try: z=net.original(x[:2])
    finally:
        for h in hooks:h.remove()
    assert set(attn)==set(LAYERS) and z.shape==(2,64,576)
    logits={p:net.read(z,s) for p,s in [('full',list(range(64))),('far',idx)]}
    scores={f'{label}_{p}':float(v[i,0]-v[i,1]) for p,v in logits.items() for i,label in enumerate(('cat','dog'))}
    scores.update({f'{label}_attn_l{l}':float(attn[l][i]) for l in LAYERS for i,label in enumerate(('cat','dog'))})
    assert all(np.isfinite(list(scores.values())))
    return scores,logits

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=2);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    verify_model();from validate import run
    dataset=run();torch.set_num_threads(a.threads);torch.manual_seed(173);np.random.seed(173);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    actual=units('train');chosen=[actual[i] for i in SAMPLE]
    reference=Path('runs/bias18/train/raw.csv'); reference_meta=json.loads(reference.with_name('run.json').read_text()); assert reference_meta['manifest']==digest(Path('assets/pets/clean.json'))
    refs={r['id']:r for r in read_rows(reference)};assert len(refs)==320
    for u in chosen:
        assert all(refs[u['id']][k]==str(u[k]) for k in ('cat','dog','seed'))
    keys=[(u['id'],crop,str(int(texture))) for u in chosen for crop,texture in VARIANTS]
    meta={'scope':'systematic 8 training pairs, 4 conditions each; exploratory, no held-out evaluation or optimization','sample_indices':list(SAMPLE),'variants':VARIANTS,'dataset_sha256':dataset,'manifest_sha256':digest(Path('assets/pets/clean.json')),'train_reference_raw_sha256':digest(reference),'train_reference_meta_sha256':digest(reference.with_name('run.json')),'model_revision':PLAN['revision'],'packages':{l.split('==')[0]:version(l.split('==')[0]) for l in Path('requirements.txt').read_text().splitlines()},'python':platform.python_version(),'threads':a.threads,'code_sha256':{str(p):digest(p) for p in [Path(__file__),Path('routegap/data.py'),Path('routegap/model.py')]}}
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(str(OUT/'.writer.lock'),timeout=0):
        info=OUT/'run.json';raw=OUT/'raw.csv';payload=json.dumps(meta,indent=2)
        if info.exists():
            assert a.resume and info.read_text()==payload,'resume metadata mismatch'
        else:
            assert not raw.exists();atomic(info,payload)
        rows=read_rows(raw) if raw.exists() else []
        assert [(r['id'],r['crop'],r['texture']) for r in rows]==keys[:len(rows)]
        net=Engine('cpu')
        with torch.inference_mode():
            audit=geometry(net,images(chosen[0]));atomic(OUT/'geometry.json',json.dumps(audit,indent=2));print('GEOMETRY',audit,flush=True)
            for n,(u,crop,texture) in enumerate((u,c,t) for u in chosen for c,t in VARIANTS):
                if n<len(rows):continue
                x=variant(u,crop,texture);s,logits=read(net,x)
                errors={}
                if crop=='fit' and not texture:
                    ref=refs[u['id']];mapping={'cat_full':'a_full_orig','dog_full':'b_full_orig','cat_far':'a_far_orig','dog_far':'b_far_orig'}
                    errors={'archived_margin_max_abs_error':max(abs(s[k]-float(ref[v])) for k,v in mapping.items())}
                    assert errors['archived_margin_max_abs_error']<=PLAN['tolerance'],errors
                    assert all((s[k]>0)==(float(ref[v])>0) for k,v in mapping.items())
                    errors['native_full_max_abs_error']=(net.native(x[:2])-logits['full']).abs().max().item();assert errors['native_full_max_abs_error']<=PLAN['tolerance']
                else:errors={'archived_margin_max_abs_error':'','native_full_max_abs_error':''}
                commit_row(raw,rows,{'id':u['id'],'cat':u['cat'],'dog':u['dog'],'crop':crop,'texture':int(texture),**s,**errors})
                print(f'{n+1}/{len(keys)} {u["id"]} {crop} texture={texture}',flush=True)
    print('Completed',len(rows),'rows',flush=True)
if __name__=='__main__':main()
