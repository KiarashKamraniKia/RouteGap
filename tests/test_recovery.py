"""Regression cases for interrupted runs, nonfinite evidence and paired linkage."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from routegap.stats import evaluate
from routegap.storage import commit_row, read_rows, resume_rows, writable

META = {"schema": 2, "manifest_sha256": "fixture", "args": {"split": "smoke"}}
UNITS = [
    {"id": f"smoke-{i:04}", "cat": f"cat_{i}", "dog": f"dog_{i}"} for i in range(2)
]


def test_interrupted_snapshot(tmp_path):
    raw = tmp_path / "raw.csv"
    rows = resume_rows(tmp_path, META, UNITS, False)
    commit_row(raw, rows, UNITS[0])
    before = raw.read_bytes()
    with patch("routegap.storage.os.replace", side_effect=OSError("interruption")):
        with pytest.raises(OSError):
            commit_row(raw, rows, UNITS[1])
    assert raw.read_bytes() == before
    restored = resume_rows(tmp_path, META, UNITS, True)
    commit_row(raw, restored, UNITS[1])
    assert [r["id"] for r in resume_rows(tmp_path, META, UNITS, True)] == [
        u["id"] for u in UNITS
    ]


@pytest.mark.parametrize(
    "damage", ["truncated", "duplicate", "value", "meta", "linked_image", "overwrite"]
)
def test_resume_rejects(tmp_path, damage):
    raw = tmp_path / "raw.csv"
    rows = resume_rows(tmp_path, META, UNITS, False)
    commit_row(raw, rows, UNITS[0])
    text = raw.read_text()
    if damage == "truncated":
        raw.write_text(text[:-12])
    if damage == "duplicate":
        raw.write_text(text + text.splitlines()[-1] + "\n")
    if damage == "value":
        raw.write_text(text.replace("cat_0", "cat_1"))
    meta = dict(META, manifest_sha256="changed") if damage == "meta" else META
    units = [dict(UNITS[0], cat="cat_2")] if damage == "linked_image" else UNITS
    with pytest.raises(ValueError):
        resume_rows(tmp_path, meta, units, damage != "overwrite")


@pytest.mark.parametrize(
    "field,value",
    [("pruned_err", "nan"), ("native_err", "-1"), ("null_err", "0.1"), ("cat", "LEAK")],
)
def test_bad_stored_evidence(tmp_path, field, value):
    folder = Path("results/pilot")
    shutil.copy(folder / "run.json", tmp_path)
    rows = read_rows(folder / "raw.csv")
    rows[0][field] = rows[1]["cat"] if value == "LEAK" else value
    with (tmp_path / "raw.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        evaluate(tmp_path)


def test_reference_is_read_only():
    with pytest.raises(ValueError):
        writable(Path("results/pilot/summary.json"))


def test_cli_golden_table(tmp_path):
    for name in ("run.json", "raw.csv"):
        shutil.copy(Path("results/pilot") / name, tmp_path)
    subprocess.run([sys.executable, "evaluate.py", str(tmp_path)], check=True)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (
        summary["interaction"]
        == json.loads(Path("results/pilot/summary.json").read_text())["interaction"]
    )
    assert (tmp_path / "table.csv").stat().st_size > 100
