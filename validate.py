"""Independent split and near-duplicate audit. Never auto-delete ambiguous cases."""
import hashlib,json,csv
from pathlib import Path
from PIL import Image
import numpy as np
from routegap import PLAN as P
from routegap.provenance import digest, SPLIT_HASHES
from routegap.data import units
root=Path('assets/pets')
def run():
    manifest=root/'splits.json'
    key=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if key!='087b75b43adcde94a89368ea9d47f45d1d90f89eae088d8aadab48a81a12de68':raise ValueError('manifest changed')
    import hashlib as dig
    if dig.sha256((root/'clean.json').read_bytes()).hexdigest()!='bd6ec175154ecae199ebd206bb5e1831a92f022935e95fa2171e9ed3e7c2b573':raise ValueError('clean manifest changed')
    hashes=set();entries=[];identities={}
    for split in P['n']:
        for r in units(split):
            for kind in ('cat','dog'):
                if kind not in r:continue
                name=r[kind];p=root/'images'/(name+'.jpg')
                digest=hashlib.sha256(p.read_bytes()).digest()
                if digest in hashes:raise ValueError('duplicate')
                hashes.add(digest)
                identities[name]=digest.hex()
                with Image.open(p) as im:
                    im=im.convert('RGB')
                    ar=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
                    h=int.from_bytes(np.packbits(ar[:,1:]>ar[:,:-1]).tobytes(),'little')
                entries.append((name,split,h))
    Path('runs').mkdir(exist_ok=True)
    with open('runs/near_duplicates.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['image_a','split_a','image_b','split_b','hamming']);count=0
        for j,(a,sa,ha) in enumerate(entries):
            for b,sb,hb in entries[:j]:
                delta=(ha^hb).bit_count()
                if delta<=4:w.writerow([a,sa,b,sb,delta]);count+=1
    if count:
        raise ValueError(f"{count} unresolved near-duplicate candidates; see runs/near_duplicates.csv")
    if len(hashes)!=2300:
        raise ValueError("Expected 2300 unique used photographs")
    fingerprint=hashlib.sha256(json.dumps(identities,sort_keys=True).encode()).hexdigest()
    if fingerprint!=Path('configs/used_images.sha256').read_text().strip():
        raise ValueError("Used image contents differ from the verified official archives")
    print('manifest' ,key,'unique',len(hashes),'dHash candidates',count)
    return fingerprint
if __name__=='__main__':run()
