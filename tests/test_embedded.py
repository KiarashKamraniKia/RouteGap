"""No model download needed for the stored experiment."""
import csv,json
from pathlib import Path
from routegap.stats import evaluate
from sensitivity import summary
import pytest

def test_pilot_recomputes():
    folder=Path('results/pilot')
    s=evaluate(folder)
    assert s==json.loads((folder/'summary.json').read_text())
    assert s['n']==48 and s['decision']=='GO'
    assert summary(folder)['negative_pairs']==42
def test_incomplete_blocked(tmp_path):
    src=Path('results/pilot')
    (tmp_path/'run.json').write_bytes((src/'run.json').read_bytes())
    (tmp_path/'raw.csv').write_text((src/'raw.csv').read_text().splitlines()[0]+'\n')
    with pytest.raises(ValueError):evaluate(tmp_path)
