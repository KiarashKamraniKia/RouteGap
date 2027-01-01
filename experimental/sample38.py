"""Freeze new natural multi-object COCO validation samples before scoring."""
import concurrent.futures
import json
import random
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask

P = Path('assets/coco')
OUT = Path('runs/v38')
def samples():
    data = json.loads((P/'annotations/instances_val2017.json').read_text())
    names = {x['id']:x['name'] for x in data['categories']}
    by = {}
    for a in data['annotations']:
        by.setdefault(a['image_id'], []).append(a)
    chosen = []
    for im in sorted(data['images'], key=lambda i:i['id']):
        anns = by.get(im['id'], [])
        if len(anns)<3 or any(a['iscrowd'] for a in anns):
            continue
        cats = [a['category_id'] for a in anns]
        if len(set(cats))<2:
            continue
        for a in sorted(anns,key=lambda a:-a['area']):
            if cats.count(a['category_id'])!=1 or a['category_id'] in (17,18):
                continue
            m = mask.decode(mask.merge(mask.frPyObjects(a['segmentation'],im['height'],im['width'])))
            m = np.array(Image.fromarray(m).resize((512,512),Image.Resampling.NEAREST),bool)
            src = np.flatnonzero(m.reshape(8,64,8,64).any((1,3))).tolist()
            if not 4<=len(src)<=18 or m.mean()<.03:
                continue
            chosen.append(dict(id=im['file_name'], image_id=im['id'], positive=names[a['category_id']], source=src, ann=a['id'], present=sorted(names[c] for c in set(cats))))
            break
        if len(chosen)==208:
            break
    assert len(chosen)==208
    # First 108 were used in v33a and v33b through v37. Same category frequencies in yes and no.
    rows = chosen[108:]
    rng = random.Random(173)
    # Bipartite matching between images and positive-category slots (one per image).
    slots = list(range(len(rows)))
    rng.shuffle(slots)
    owner = {}
    def match(i, visited):
        for s in slots:
            if s in visited or rows[s]['positive'] in rows[i]['present']:
                continue
            visited.add(s)
            if s not in owner or match(owner[s],visited):
                owner[s] = i
                return True
        return False
    for i in range(len(rows)):
        assert match(i,set()), 'No perfect absent-label matching'
    for s,i in owner.items():
        rows[i]['negative'] = rows[s]['positive']
    assert sorted(r['positive'] for r in rows)==sorted(r['negative'] for r in rows)
    assert all(r['negative'] not in r['present'] for r in rows)
    return rows

def fetch(r):
    f=P/r['id']
    if not f.exists():
        tmp=f.with_suffix('.tmp')
        subprocess.run(['curl','-fsSL','--connect-timeout','15','--max-time','45','--retry','2','https://s3.amazonaws.com/images.cocodataset.org/val2017/'+r['id'],'-o',str(tmp)],check=True)
        with Image.open(tmp) as im:
            im.verify()
        tmp.replace(f)
    print(r['id'],r['positive'],r['negative'],flush=True)

def main():
    rows=samples()
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'manifest.json'
    payload=json.dumps(rows,indent=2)+'\n'
    if p.exists(): assert p.read_text()==payload
    else: p.write_text(payload)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch,rows))
if __name__=='__main__': main()
