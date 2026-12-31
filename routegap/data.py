from pathlib import Path
import json,random
import numpy as np
from PIL import Image,ImageOps
import torch
from . import PLAN

def units(split):
    rows=json.loads((Path('assets/pets') / ('splits.json' if split in ('pilot','smoke') else 'clean.json')).read_text())
    sub=[r for r in rows if r['split']==split]
    if len(sub)!=PLAN['n'][split] or len(set(r['id'] for r in sub))!=len(sub):
        raise ValueError('Bad manifest')
    return sub

def picture(name,side):
    with Image.open('assets/pets/images/'+name+'.jpg') as im:
        return ImageOps.fit(im.convert('RGB'),(side,side),method=Image.Resampling.BICUBIC)

def images(row,texture=False):
    """Paired unit: cat, dog, shared neutral. Natural audit: original, occluded, occluded."""
    rng=np.random.default_rng(row['seed'])
    shade=int(rng.integers(95,161))
    ref=np.full((512,512,3),shade,dtype=np.uint8)
    if texture:
        ref=np.asarray(Image.fromarray(rng.integers(48,202,(32,32,3),dtype=np.uint8))
                       .resize((512,512),Image.Resampling.BILINEAR)).copy()
    mid=np.s_[128:384,128:384,:]
    if row['split']=='ood':
        a=np.asarray(picture(row.get('cat',row.get('dog')),512))
        b=a.copy();b[mid]=ref[mid];ref=b.copy()
    else:
        a,b=ref.copy(),ref.copy()
        a[mid]=np.asarray(picture(row['cat'],256));b[mid]=np.asarray(picture(row['dog'],256))
    x=torch.from_numpy(np.stack([a,b,ref])).permute(0,3,1,2).float()/127.5-1
    check(x)
    return x

def check(x):
    if x.shape!=(3,3,512,512) or not x.isfinite().all():raise ValueError('bad shape or values')
    outside=torch.ones(512,512,dtype=torch.bool);outside[128:384,128:384]=False
    if (x[:,:,outside]!=x[2:3,:,outside]).any():raise ValueError('edit outside central support')
    if torch.equal(x[0],x[1]):raise ValueError('identical pair')

def select(policy,k,seed=173):
    d=[max(0,2-i//8,i//8-5)**2+max(0,2-i%8,i%8-5)**2 for i in range(64)]
    src=[i for i,v in enumerate(d) if v==0]
    other=[i for i in range(64) if i not in src]
    rng=random.Random(seed)
    if policy=='full':return list(range(64))
    if policy=='oracle':return src
    if not 0<k<=48:raise ValueError('infeasible budget')
    rng.shuffle(other)
    if policy=='far':other.sort(key=lambda i:-d[i])
    elif policy=='near':other.sort(key=lambda i:d[i])
    elif policy=='uniform':return [i*64//k for i in range(k)]
    elif policy=='random':return sorted(rng.sample(range(64),k))
    elif policy!='outside':raise ValueError(policy)
    return sorted(other[:k])

def groups(idx,device='cpu'):
    if not idx or list(idx)!=sorted(set(idx)) or min(idx)<0 or max(idx)>=64:
        raise ValueError('Invalid indices')
    v=torch.full((8,8),2,dtype=torch.long);v[2:6,2:6]=0
    if (v.flatten()[idx]==0).any():raise ValueError('Readout overlaps source')
    v.view(-1)[idx]=1
    return v.repeat_interleave(4,0).repeat_interleave(4,1).flatten().to(device)
