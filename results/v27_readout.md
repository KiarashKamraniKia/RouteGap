# Fixed-prompt readout audit, v27

Does token location matter when the prompt stays fixed? Post-hoc reanalysis of archived open-cell margins, same 600 cat/dog pairs, no threshold fitting or new inference. Run the script below from the checkpoint root.

| Readout | Plain BA | Texture cats correct | Texture dogs correct | Texture BA |
|---|---:|---:|---:|---:|
| Far |71.33%|99|600|58.25%|
| Near |89.58%|422|600|85.17%|
| Outside |84.42%|335|600|77.92%|
| Uniform |99.17%|591|599|99.17%|
| Central (oracle) |91.92%|571|598|97.42%|
| Full |99.25%|569|598|97.25%|

Near and Far exclude the center. Near improved Texture balanced accuracy by 26.92 percentage points (unadjusted paired 95% bootstrap interval 24.33 to 29.42). Uniform corrected 492 cat errors and introduced one dog error vs Far. The current Uniform stride selects columns 0 and 4 of the 8x8 grid, including four central tokens. Full uses 64 tokens, others 16. Direct access to the center changes the scientific question. Keep Far for the route experiment. Token selection also changes retained positional indices. These results do not isolate an encoder defect or establish generalization. Prompt order also matters: on plain Far, reversal increased cat recall from 256/600 to 530/600 and reduced dog recall from 600/600 to 550/600. Texture reversal was not tested.

```python
import csv
import numpy as np

def load(run):
    with open(f"runs/{run}/raw.csv", newline="") as f:
        return list(csv.DictReader(f))

def ids(rows):
    return [(r["id"], r["cat"], r["dog"]) for r in rows]

base = load("test")
assert len(set(ids(base))) == len(base) == 600
for run in ("test", "ablation_reverse", "ablation_texture"):
    rows = load(run)
    assert ids(rows) == ids(base)
    for p in ("11", "near", "outside", "uniform", "oracle", "full"):
        a, b = np.array([[float(r[k+"_"+p]) for r in rows] for k in "ab"])
        assert np.isfinite([a,b]).all() and (a != 0).all() and (b != 0).all()
        cat, dog = a > 0, b < 0
        ba = (cat.astype(float) + dog) / 2
        if p == "11":
            ref, cats = ba, cat
        idx = np.random.default_rng(173).integers(600, size=(10000,600))
        ci = np.percentile((ba-ref)[idx].mean(1)*100, [2.5,97.5])
        print(run,p,cat.sum(),dog.sum(),ba.mean()*100,(cat & ~cats).sum(),(~cat & cats).sum(),ci)
```
