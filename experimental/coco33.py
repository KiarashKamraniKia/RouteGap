"""Engineering pilot only. Freeze first eight eligible validation images by ID."""
import json,random,subprocess,concurrent.futures
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask
P=Path('assets/coco')
D=Path('runs/v33')
def sample():
    data=json.loads((P/'annotations/instances_val2017.json').read_text())
    names={x['id']:x['name'] for x in data['categories']}
    by={}
    for a in data['annotations']:by.setdefault(a['image_id'],[]).append(a)
    done=0
    for im in sorted(data['images'],key=lambda i:i['id']):
        anns=by.get(im['id'],[])
        if len(anns)<3 or any(a['iscrowd'] for a in anns):continue
        cats=[a['category_id'] for a in anns]
        if len(set(cats))<2:continue
        for a in sorted(anns,key=lambda a:-a['area']):
            if cats.count(a['category_id'])!=1 or a['category_id'] in (17,18):continue
            m=mask.decode(mask.merge(mask.frPyObjects(a['segmentation'],im['height'],im['width'])))
            m=np.array(Image.fromarray(m).resize((512,512),Image.Resampling.NEAREST),bool)
            src=np.flatnonzero(m.reshape(8,64,8,64).any((1,3))).tolist()
            if not 4<=len(src)<=18 or m.mean()<.03:continue
            keep=sorted(random.Random(173+im['id']).sample(sorted(set(range(64))-set(src)),16))
            yield im['file_name'],names[a['category_id']],a['id'],src,keep,m
            done+=1
            if done==8:return
            break
def fetch(u):
    f=P/u[0]
    if not f.exists():subprocess.run(['curl','-fsSL','--retry','2','https://s3.amazonaws.com/images.cocodataset.org/val2017/'+u[0],'-o',str(f)],check=True)
    print(u[:3],flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,sample()))
