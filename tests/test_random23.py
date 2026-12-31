import pytest
import torch
from experimental import bias_eval18 as bias, random_fix23 as fix
from routegap import data


def test_random_pair_mask(monkeypatch):
    row = dict(id="sample", cat="a", dog="b", seed=1447386188)
    calls = []

    class Fake:
        def original(self, x):
            return x

        def read(self, z, ix):
            calls.append(ix)
            return torch.zeros(2, 2)

    monkeypatch.setattr(data, "images", lambda r: [0, 1])
    bias.compute(Fake(), dict(orig=0, rev=1), row)
    expected = fix.mask(row)
    assert expected != data.select("random", 16, 173)
    for offset in (0, 6):
        assert calls[offset + 4] == expected
        assert calls[offset + 2] == data.select("outside", 16, row["seed"])
        assert calls[offset] == data.select("far", 16, 173)


def test_reference_guard():
    ref = [dict(id=str(i), cat="a", dog="b", a_random=1, b_random=0) for i in range(6)]
    rows = [dict(x, a_random_orig=1, b_random_orig=0) for x in ref]
    assert fix.overlap(rows, ref) == 0
    for field, value in [
        ("id", "bad"),
        ("cat", "bad"),
        ("b_random_orig", float("nan")),
        ("b_random_orig", 0.003),
    ]:
        bad = rows[:-1] + [dict(rows[-1], **{field: value})]
        with pytest.raises(ValueError):
            fix.overlap(bad, ref)


@pytest.mark.parametrize("bad", [False, True])
def test_selection(monkeypatch, bad):
    def scores(path):
        value = 10 if bad and "dev" in str(path) else 0
        return [
            {
                f"{side}_{pol}_{order}": 1 if side == "a" else value
                for side in "ab"
                for pol in bias.POL
                for order in ["orig", "rev"]
            }
        ]

    monkeypatch.setattr(bias, "read_rows", scores)
    monkeypatch.setattr(bias, "check_data", lambda data: None)
    monkeypatch.setattr(bias, "digest", str)
    result = bias.select_models()
    assert len(result["trials"]) == 36
    for pick in result["picks"].values():
        if bad:
            assert pick == dict(feasible=False, chosen=None)
        else:
            assert pick["policy"] == "far" and pick["order"] == "orig"
            assert not pick["calibrated"] and pick["dev_ba_gain_vs_original"] == 0
