"""Offline interventions and realistic validation failures with tiny image fixtures."""

import csv
import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image

import validate
from prepare import prepare
from routegap.data import groups, select
from routegap.model import CELLS, attention
from test_core import Attention


@pytest.mark.parametrize("kind", ["exact", "perceptual"])
def test_split_leakage_fails_closed(tmp_path, monkeypatch, kind):
    manifests = Path("verification_v2/data").resolve()
    monkeypatch.chdir(tmp_path)
    root = Path("assets/pets")
    (root / "images").mkdir(parents=True)
    for name in ("splits.json", "clean.json"):
        shutil.copy(manifests / name, root / name)
    # The input file identities represent two different split records.
    left, right = root / "images/left.jpg", root / "images/right.jpg"
    Image.new("RGB", (32, 32), "red").save(left)
    if kind == "exact":
        shutil.copy(left, right)
    else:
        Image.new("RGB", (32, 32), "blue").save(right)
    rows = {"train": [{"cat": "left"}], "test": [{"cat": "right"}]}
    monkeypatch.setattr(validate, "units", lambda split: rows.get(split, []))
    with pytest.raises(ValueError, match="duplicate"):
        validate.run()
    if kind == "perceptual":
        with Path("runs/near_duplicates.csv").open() as stream:
            findings = list(csv.DictReader(stream))
        assert len(findings) == 1 and findings[0]["hamming"] == "0"
        assert {findings[0]["split_a"], findings[0]["split_b"]} == {"train", "test"}


def test_offline_preparation_missing_asset(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copy("configs/downloads.json", tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="offline asset"):
        prepare(offline=True)


def test_explicit_replay_oracle():
    # Build the K/V separately for every individual query in a tiny attention layer.
    # This independent implementation exercises the values *and* softmax denominator.
    torch.manual_seed(173)
    module = Attention()
    x = torch.randn(9, 6, 8)
    group = torch.tensor([0, 2, 1, 1, 2, 0])
    actual = attention(module, x, group, CELLS, "replay")
    for n, cell in enumerate(CELLS):
        for image in (n * 2, n * 2 + 1):
            for i, area in enumerate(group.tolist()):
                blocked = bool(area and cell[area - 1] == "0")
                live = x[image].clone()
                if blocked:
                    live[group == 0] = x[-1, group == 0]
                q = module.q_proj(x[image, i]).reshape(2, 1, 4)
                k = module.k_proj(live).reshape(6, 2, 4).transpose(0, 1)
                v = module.v_proj(live).reshape(6, 2, 4).transpose(0, 1)
                weights = torch.softmax(q @ k.transpose(1, 2) / 2, dim=-1)
                expected = module.out_proj((weights @ v).reshape(8))
                torch.testing.assert_close(
                    actual[image, i], expected, atol=1e-6, rtol=0
                )


def test_exact_far_support():
    idx = select("far", 16)
    assert idx == [0, 1, 5, 6, 7, 8, 15, 16, 32, 39, 48, 55, 56, 57, 62, 63]
    assert torch.bincount(groups(idx)).tolist() == [16 * 16, 16 * 16, 32 * 16]


def test_probe_split_leakage(tmp_path):
    from train import check_disjoint

    for split in ("train", "dev"):
        folder = tmp_path / split
        folder.mkdir()
        (folder / "raw.csv").write_text(
            f"id,cat,dog\n{split}-0000,same_cat,{split}_dog\n"
        )
    with pytest.raises(ValueError, match="leakage"):
        check_disjoint(tmp_path, ["train", "dev"])


def test_v2_reconstructs_candidate_logits(tmp_path):
    from routegap.stats import evaluate
    from routegap.storage import read_rows, signature

    folder = Path("verification_v2/smoke")
    shutil.copy(folder / "run.json", tmp_path)
    rows = read_rows(folder / "raw.csv")
    rows[0]["logit_a_11_cat"] = str(float(rows[0]["logit_a_11_cat"]) + 1.0)
    rows[0]["row_sha256"] = signature(rows[0])
    with (tmp_path / "raw.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="margin"):
        evaluate(tmp_path)


@pytest.mark.parametrize("window", ["all", "early", "late"])
def test_closure_scope(tmp_path, window):
    import json
    from routegap.stats import evaluate
    from routegap.storage import read_rows, signature

    folder = Path("verification_v2/smoke")
    meta = json.loads((folder / "run.json").read_text())
    meta["args"]["window"] = window
    (tmp_path / "run.json").write_text(json.dumps(meta))
    rows = read_rows(folder / "raw.csv")
    # Change just the recorded gate deviation to exercise the protocol's decision.
    rows[0]["null_err"] = "0.01"
    rows[0]["row_sha256"] = signature(rows[0])
    with (tmp_path / "raw.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if window == "all":
        with pytest.raises(ValueError, match="control"):
            evaluate(tmp_path)
    else:
        assert evaluate(tmp_path)["control_max"] == 0.01
