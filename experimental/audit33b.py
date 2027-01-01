"""Check the released v33b snapshot or a locally regenerated run."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from experimental.report33b import BUDGETS, METHODS, report
from routegap.storage import read_rows


def audit(folder):
    meta = json.loads((folder / 'run.json').read_text())
    manifest = folder / 'manifest.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == meta['manifest_sha256']
    samples = json.loads(manifest.read_text())
    rows = read_rows(folder / 'raw.csv')
    assert len(rows) == len(samples) == len({r['id'] for r in rows}) == 100
    assert len(set(meta['image_sha256'].values())) == 100
    assert Counter(r['positive'] for r in rows) == Counter(r['negative'] for r in rows)
    for row, sample in zip(rows, samples, strict=True):
        assert row['row_sha256']
        assert all(row[key] == sample[key] for key in ('positive', 'negative', 'id'))
        assert sample['positive'] in sample['present'] and sample['negative'] not in sample['present']
        assert list(map(int, row['source'].split())) == sample['source']
        for side in ('positive', 'negative'):
            assert np.isfinite(float(row[side + '_full']))
            for k in BUDGETS:
                for method in METHODS:
                    key = f'{side}_{k}_{method}'
                    assert np.isfinite(float(row[key]))
                    idx = list(map(int, row[key + '_indices'].split()))
                    assert idx == sorted(set(idx)) and len(idx) == k and 0 <= min(idx) <= max(idx) < 64
                    if method in ('random','uniform'):
                        assert row[key + '_indices'] == row[f'positive_{k}_{method}_indices']
    parity = [float(v) for key, v in rows[0].items() if key.endswith('_parity')]
    assert len(parity) == 6 and max(parity) <= .002
    with (folder / 'summary.csv').open() as f:
        actual = list(csv.DictReader(f))
    for out, ref in zip(actual, report(rows), strict=True):
        for key, val in ref.items():
            if isinstance(val, str):
                assert out[key] == val
            else:
                assert np.isclose(float(out[key]), val, atol=1e-8, rtol=0)
    print('PASS', len(rows), 'images,', len(actual), 'conditions, max first-image parity error', max(parity))


if __name__ == '__main__':
    audit(Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/v33b'))
