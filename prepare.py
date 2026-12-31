"""Download pinned artifacts, extract selected JPEGs and validate the split."""
import argparse
import json,tarfile,hashlib,random,io,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
from PIL import Image
from routegap import PLAN as P

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(item):
    name,digest=item
    p=Path(name);p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists() and sha(p)==digest:return
    base=('https://www.robots.ox.ac.uk/~vgg/data/pets/data/' if name.startswith('assets/pets/')
          else f"https://huggingface.co/{P['model']}/resolve/{P['revision']}/")
    part=p.with_suffix('.partial')
    for i in range(3):
        try:
            with requests.get(base+p.name,stream=True,timeout=120) as r:
                r.raise_for_status()
                with part.open('wb') as f:
                    for block in r.iter_content(1024*1024):f.write(block)
            if sha(part)!=digest:raise ValueError('Hash mismatch: '+name)
            part.replace(p);return
        except (requests.RequestException,ValueError,OSError):
            if i==2:raise

def cleaned(path):
    rows=json.loads(path.read_text())
    for r in rows:
        if r['split']=='train' and r.get('cat')=='Bombay_146':r['cat']='Bombay_100'
        if r['split']=='test' and r.get('cat')=='Bombay_57':r['cat']='Bombay_200'
    out=path.with_name('clean.json')
    out.write_bytes(json.dumps(rows,indent=1).encode())
    print('Deduplicated train and test',sha(out))

def prepare(offline=False):
    with ThreadPoolExecutor(4) as pool:
        assets=json.loads(Path('configs/downloads.json').read_text())
        if offline:
            for name,expected in assets.items():
                if not Path(name).is_file() or sha(Path(name))!=expected:
                    raise ValueError(f"Missing or invalid offline asset: {name}")
        else:
            list(pool.map(download,assets.items()))
    rng=random.Random(P['seed']); d=Path('assets/pets')
    buckets={k:[[],[]] for k in ('trainval','test','ood')}
    with tarfile.open(d/'annotations.tar.gz') as t:
        for split in ('trainval','test'):
            for l in t.extractfile('annotations/'+split+'.txt').read().decode().splitlines():
                name,breed,species,_=l.split()
                dest='ood' if int(breed) in P['ood_breeds'] else split
                if dest=='ood' and split!='test':continue
                buckets[dest][int(species)-1].append(name)
    for a,b in buckets.values():rng.shuffle(a);rng.shuffle(b)
    # Exact byte duplicates cannot cross subsets. Check the complete used pool.
    im=d/'images';im.mkdir(exist_ok=True)
    candidates={x for pair in buckets.values() for names in pair for x in names}
    seen=set();allowed=set()
    with tarfile.open(d/'images.tar.gz','r|gz') as t:
        for m in t:
            n=Path(m.name).stem
            if not m.isfile() or n not in candidates or m.name!=f'images/{n}.jpg':continue
            blob=t.extractfile(m).read();digest=hashlib.sha256(blob).hexdigest()
            if digest in seen:continue
            try:
                with Image.open(io.BytesIO(blob)) as pic:pic.verify()
            except (ValueError,OSError):continue
            seen.add(digest);allowed.add(n)
            (im/(n+'.jpg')).write_bytes(blob)
    for pair in buckets.values():
        for names in pair:names[:]=[n for n in names if n in allowed]
    records=[];used=set()
    for split,num in P['n'].items():
        aa,bb=buckets[split if split in ('test','ood') else 'trainval']
        for i in range(num):
            unit=dict(id=f'{split}-{i:04d}',split=split,seed=rng.randrange(2**31))
            if split!='ood':unit.update(cat=aa.pop(),dog=bb.pop())
            else:unit.update({('cat','dog')[i%2]:(aa,bb)[i%2].pop()})
            for label in ('cat','dog'):
                if label in unit:
                    if unit[label] in used:raise ValueError('Duplicate image')
                    used.add(unit[label])
            records.append(unit)
    path=d/'splits.json';path.write_bytes(json.dumps(records,indent=1).encode())
    cleaned(path)
    print('OK',len(used),'unique photographs',len(records),'units',P['n'],sha(path))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true',help='Require all pinned files in assets/')
    from filelock import FileLock
    args=parser.parse_args()
    with FileLock('.prepare.lock',timeout=0):
        prepare(args.offline)
