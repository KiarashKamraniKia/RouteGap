"""Descriptive crop/EXIF audit of immutable, verified image files; no model inference."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image
import numpy as np
from routegap.storage import read_rows
from routegap.provenance import digest

OUT=Path('runs/v28')
def main():
    manifest=Path('assets/pets/clean.json');expected=json.loads(Path('runs/test/run.json').read_text())['manifest_sha256'];assert digest(manifest)==expected
    names={r[k] for r in json.loads(manifest.read_text()) for k in ('cat','dog') if k in r}
    images=Path('assets/pets/images'); hashes={n:digest(images/(n+'.jpg')) for n in names};assert len(hashes)==len(set(hashes.values()))==2300
    assert hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()==Path('configs/used_images.sha256').read_text().strip()
    base,tex=[read_rows(Path('runs')/d/'raw.csv') for d in ('test','ablation_texture')];assert len(base)==len(tex)==600
    rows=[]
    for a,b in zip(base,tex,strict=True):
        assert all(a[x]==b[x] for x in ('id','cat','dog'))
        for i,(label,side) in enumerate((('cat','a'),('dog','b'))):
            n=a[label]
            with Image.open(images/(n+'.jpg')) as im:
                w,h=im.size;orient=int(im.getexif().get(274,1))
            # ImageOps.fit crops a centered square before resizing, without EXIF transposition.
            keep=min(w,h)/max(w,h)
            good=lambda r:int(float(r[f'{side}_11'])>0 if label=='cat' else float(r[f'{side}_11'])<=0)
            rows.append({'id':a['id'],'class':label,'name':n,'width':w,'height':h,'exif_orientation':orient,'source_area_fraction_retained':keep,'base_far_correct':good(a),'texture_far_correct':good(b)})
    with (OUT/'crop_dimensions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={}
    for label in ('cat','dog'):
        rs=[r for r in rows if r['class']==label];v=np.array([r['source_area_fraction_retained'] for r in rs]);ok=np.array([r['texture_far_correct'] for r in rs],bool)
        result[label]={'n':len(rs),'retained_area_mean':float(v.mean()),'retained_area_median':float(np.median(v)),'area_lt_0_75':int((v<.75).sum()),'nonstandard_exif_orientation':sum(r['exif_orientation']!=1 for r in rs),'texture_correct_n':int(ok.sum()),'texture_correct_mean_area':float(v[ok].mean()) if ok.any() else None,'texture_incorrect_mean_area':float(v[~ok].mean()) if (~ok).any() else None}
    (OUT/'crop_summary.json').write_text(json.dumps({'scope':'descriptive source canvas crop, not segmentation or causal effect; no policy selection','class_summary':result,'manifest_sha256':expected},indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
