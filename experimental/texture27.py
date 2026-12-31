"""Audit the Python patch change, then compute a descriptive paired texture contrast."""

import argparse
import json
import platform
import random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from routegap import PLAN
from routegap.stats import ci, evaluate
from routegap.storage import read_rows, atomic, commit_row
from routegap.provenance import digest
from experimental.paired24 import paired, compare

BASE = Path("runs/test")
TEXTURE = Path("runs/ablation_texture")
OUT = Path("runs/v27")
SAMPLE = (0, 119, 239, 359, 479, 599)


def metadata():
    a, b = [json.loads((d / "run.json").read_text()) for d in (BASE, TEXTURE)]
    args = []
    versions = []
    for m in (a, b):
        m.pop("run_id")
        args.append(m.pop("args"))
        args[-1].pop("out", None)
        versions.append(m.pop("python"))
    expected = dict(args[0], texture=True)
    if (
        a != b
        or expected != args[1]
        or args[0]["texture"]
        or any(v.split(".")[:2] != ["3", "12"] for v in versions)
    ):
        raise ValueError("Protocol mismatch")
    return args[0], versions


def replicate():
    import torch
    from routegap.data import units
    from routegap.model import Engine
    from routegap.provenance import verify_model
    from run_pilot import compute
    from validate import run as validate

    args, versions = metadata()
    verify_model()
    m = json.loads((TEXTURE / "run.json").read_text())
    if (
        platform.python_version() != versions[1]
        or validate() != m["dataset_sha256"]
        or any(digest(Path(k)) != v for k, v in m["code_sha256"].items())
    ):
        raise ValueError("Current environment differs from texture run")
    torch.set_num_threads(2)
    torch.manual_seed(173)
    np.random.seed(173)
    random.seed(173)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = Engine("cpu")
    us = units("test")
    rows = []
    with torch.inference_mode():
        for i in SAMPLE:
            row = compute(net, us[i], SimpleNamespace(**args), True)
            commit_row(OUT / "replication.csv", rows, row)
            print(row["id"], flush=True)


def report():
    _, versions = metadata()
    a, b = read_rows(BASE / "raw.csv"), read_rows(TEXTURE / "raw.csv")
    paired(a, b)
    for d in (BASE, TEXTURE):
        evaluate(d)
    if len(a) != 600 or len(b) != 600:
        raise ValueError("Incomplete run")
    r = read_rows(OUT / "replication.csv")
    ref = [a[i] for i in SAMPLE]
    paired(ref, r)
    keys = [
        k
        for k in a[0]
        if k.startswith(("logit_", "a_", "b_", "d_")) or k == "interaction"
    ]
    max_delta = max(
        abs(float(x[k]) - float(y[k]))
        for x, y in zip(ref, r, strict=True)
        for k in keys
    )
    changed = sum(
        (float(x[k]) > 0) != (float(y[k]) > 0)
        for x, y in zip(ref, r, strict=True)
        for k in keys
        if k.startswith(("a_", "b_"))
    )
    if max_delta > PLAN["tolerance"] or changed:
        raise ValueError("Replication mismatch")
    draws = np.random.default_rng(173).integers(600, size=(10000, 600))

    def scores(rows):
        return np.array([[float(r[k]) for k in ("a_11", "b_11")] for r in rows])

    ref, cur = scores(a), scores(b)

    def metrics(rows, m):
        ok = np.column_stack([m[:, 0] > 0, m[:, 1] <= 0])
        return dict(
            I=np.array([float(r["interaction"]) for r in rows]),
            ba=ok.mean(1),
            cat=ok[:, 0],
            dog=ok[:, 1],
            d11=np.array([float(r["d_11"]) for r in rows]),
        )

    u, v = metrics(a, ref), metrics(b, cur)
    result = {
        k: dict(
            base=ci(u[k], draws),
            texture=ci(v[k], draws),
            change=ci(v[k].astype(float) - u[k].astype(float), draws),
        )
        for k in u
    }
    ok, fixed, broken = compare(ref, cur)
    result.update(
        negative=int((v["I"] < 0).sum()),
        base_negative=int((u["I"] < 0).sum()),
        fixed=fixed.sum(0).tolist(),
        new_errors=broken.sum(0).tolist(),
        replication=dict(
            python=versions,
            n=len(r),
            ids=[x["id"] for x in r],
            scores_checked=len(r) * len(keys),
            max_absolute_delta=max_delta,
            prediction_changes=changed,
        ),
        sources={
            str(d / k): digest(d / k)
            for d in (BASE, TEXTURE)
            for k in ("raw.csv", "run.json")
        },
        replication_sha256=digest(OUT / "replication.csv"),
        analysis_sha256=digest(Path(__file__)),
    )
    for n in range(50, 601, 50):
        if read_rows(OUT / f"backup{n}.csv") != b[:n]:
            raise ValueError("Backup mismatch")
    atomic(OUT / "paired.json", json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replicate", action="store_true")
    if p.parse_args().replicate:
        replicate()
    report()
