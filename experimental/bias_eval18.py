"""Companion evaluation. Run each stage separately from the repository root."""

import numpy as np, sys, json, time, random, os, hashlib
from pathlib import Path as P
from routegap.storage import read_rows, atomic, commit_row, resume_rows
from routegap import PLAN
from filelock import FileLock

ROOT = P("runs/bias23")
TRAIN = P("runs/random23/train_corrected.csv")
POL = ("far", "near", "outside", "uniform", "random", "full")


def digest(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def save(p, data):
    atomic(p, json.dumps(data, indent=2, allow_nan=False))


def arr(rows, side, pol, order):
    if order == "mean":
        return (arr(rows, side, pol, "orig") + arr(rows, side, pol, "rev")) / 2
    return np.array([float(r[f"{side}_{pol}_{order}"]) for r in rows])


def metric(c, d, t=0):
    a = float((c > t).mean())
    b = float((d <= t).mean())
    return dict(
        cat=a,
        dog=b,
        ba=(a + b) / 2,
        ncat=len(c),
        ndog=len(d),
        correct_cat=int((c > t).sum()),
        correct_dog=int((d <= t).sum()),
    )


def fit(c, d):
    cuts = np.unique(np.r_[0.0, c, d])
    return float(
        max(
            (x for x in cuts if (d <= x).mean() >= 0.98),
            key=lambda x: ((c > x).sum() + (d <= x).sum(), -abs(x), -x),
        )
    )


def check_data(data):
    from routegap.data import units

    for split, rows in zip(("train", "dev"), data, strict=True):
        for unit, row in zip(units(split), rows, strict=True):
            if any(str(unit[k]) != str(row[k]) for k in ("id", "cat", "dog", "seed")):
                raise ValueError("Pair mismatch")
            if not all(
                np.isfinite(float(row[f"{s}_{p}_{o}"]))
                for s in "ab"
                for p in POL
                for o in ("orig", "rev")
            ):
                raise ValueError("Nonfinite score")


def select_models():
    paths = [TRAIN, ROOT / "dev/raw.csv"]
    data = [read_rows(path) for path in paths]
    check_data(data)
    trials = []
    for p in POL:
        for o in ("orig", "rev", "mean"):
            (c, d), (a, b) = [(arr(r, "a", p, o), arr(r, "b", p, o)) for r in data]
            for cal, t in [(False, 0.0), (True, fit(c, d))]:
                trials.append(
                    dict(
                        policy=p,
                        order=o,
                        calibrated=cal,
                        threshold=t,
                        train=metric(c, d, t),
                        dev=metric(a, b, t),
                    )
                )
    picks = {}
    for name, pool in [
        ("far", POL[:1]),
        ("exterior", POL[:3]),
        ("unrestricted", POL[:5]),
    ]:
        valid = [x for x in trials if x["policy"] in pool and x["dev"]["dog"] >= 0.98]
        if not valid:
            picks[name] = dict(feasible=False, chosen=None)
            continue
        chosen = max(
            valid,
            key=lambda x: (x["dev"]["ba"], x["order"] != "mean", not x["calibrated"]),
        )
        baseline = next(
            x
            for x in trials
            if x["policy"] == chosen["policy"]
            and x["order"] == "orig"
            and not x["calibrated"]
        )
        picks[name] = dict(
            feasible=True,
            reads=2 if chosen["order"] == "mean" else 1,
            dev_ba_gain_vs_original=chosen["dev"]["ba"] - baseline["dev"]["ba"],
            **chosen,
        )
    return dict(
        trials=trials, picks=picks, train_dev_sha256=[digest(path) for path in paths]
    )


def compute(net, ids, r):
    from routegap.data import images, select
    import torch

    x = images(r)[:2]
    z = net.original(x)
    out = {k: r.get(k, "") for k in ("id", "cat", "dog", "seed")}
    for name, prompt in ids.items():
        net.ids = prompt
        for pol in POL:
            ix = select(
                pol,
                64 if pol == "full" else 16,
                r["seed"] if pol in ("outside", "random") else PLAN["seed"],
            )
            sc = net.read(z, ix)
            assert torch.isfinite(sc).all()
            for j, s in enumerate("ab"):
                out[f"{s}_{pol}_{name}"] = float(sc[j, 0] - sc[j, 1])
    return out


def run_dev():
    from routegap.data import units
    from routegap.model import Engine
    from routegap.provenance import verify_model
    from validate import run as validate
    import torch
    from transformers import AutoProcessor
    from PIL import Image

    torch.set_num_threads(2)
    torch.manual_seed(173)
    np.random.seed(173)
    random.seed(173)
    torch.use_deterministic_algorithms(True)
    verify_model()
    base = load(P("runs/test/run.json"))
    assert base["dataset_sha256"] == validate() and base["config"] == PLAN
    assert all(digest(k) == v for k, v in base["code_sha256"].items())
    assert digest("assets/pets/clean.json") == base["manifest_sha256"]
    if __debug__ is False:
        raise RuntimeError("Assertions required")
    net = Engine("cpu")
    proc = AutoProcessor.from_pretrained("assets/model", local_files_only=True)
    proc.image_processor.do_image_splitting = False
    proc.image_processor.do_resize = False
    q = proc.apply_chat_template(
        [
            dict(
                role="user",
                content=[dict(type="image"), dict(type="text", text=PLAN["reverse"])],
            )
        ],
        add_generation_prompt=True,
    )
    rev = proc(
        text=q, images=[Image.new("RGB", (512, 512), "gray")], return_tensors="pt"
    ).input_ids[0]
    assert (rev == net.token).sum() == 64 and not torch.equal(rev, net.ids)
    ids = {"orig": net.ids.clone(), "rev": rev}
    if load(P("runs/bias18/train/run.json"))["prompt_ids"] != {
        k: v.tolist() for k, v in ids.items()
    }:
        raise ValueError("Train and Dev prompts differ")
    split = "dev"
    folder = ROOT / split
    folder.mkdir(exist_ok=True)
    meta = {
        "schema": 2,
        "split": split,
        "base_run": base["run_id"],
        "source": digest(__file__),
        "design": digest("experimental/design.md"),
        "manifest": base["manifest_sha256"],
        "policies": POL[:0] + POL,
        "torch": str(torch.__version__),
        "prompt_ids": {k: v.tolist() for k, v in ids.items()},
        "locked": None,
        "random_seed": "per_pair",
    }
    meta["policies"] = list(POL)
    us = units(split)
    rows = resume_rows(folder, meta, us, True)
    with torch.inference_mode():
        for r in us[len(rows) :]:
            t = time.monotonic()
            row = compute(net, ids, r)
            row["sec"] = time.monotonic() - t
            commit_row(folder / "raw.csv", rows, row)
            print(row["id"], round(row["sec"], 3), flush=True)


def verify_train():
    report = load(TRAIN.with_name("report.json"))
    if (
        report["n"] != 320
        or not 0 <= report["overlap_max_delta"] <= PLAN["tolerance"]
        or report["corrected_sha256"] != digest(TRAIN)
    ):
        raise ValueError("Invalid corrected training run")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "select", "lock"])
    stage = parser.parse_args().stage
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / ".writer.lock"), timeout=0):
        verify_train()
        if stage == "dev":
            run_dev()
            return
        meta = load(ROOT / "dev/run.json")
        if (
            meta["source"] != digest(__file__)
            or meta["design"] != digest("experimental/design.md")
            or meta["manifest"] != digest("assets/pets/clean.json")
        ):
            raise ValueError("Dev provenance mismatch")
        result = select_models()
        result.update(
            source=meta["source"],
            design=meta["design"],
            prompts=meta["prompt_ids"],
            seed_rule="per_pair",
            tie="dog",
            manifest=meta["manifest"],
        )
        candidate = ROOT / "selection.json"
        lock = ROOT / "lock.json"
        if lock.exists() and load(lock) != result:
            raise ValueError("Lock conflict")
        if stage == "select":
            save(candidate, result)
        elif load(candidate) != result:
            raise ValueError("Selection has changed")
        elif not lock.exists():
            save(lock, result)
        print(json.dumps(result["picks"], indent=2))


if __name__ == "__main__":
    main()
