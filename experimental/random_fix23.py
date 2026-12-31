"""Random-only reconciliation; preserves all v22 evidence. Run from project root."""

import argparse, json, time, math
from pathlib import Path
from filelock import FileLock
from routegap import PLAN
from routegap.storage import read_rows, resume_rows, commit_row, atomic, signature
from routegap.provenance import digest

ROOT = Path("runs/random23")
OLD = Path("runs/bias18/train/raw.csv")
REF = Path("runs/train/raw.csv")
FIELDS = [f"{s}_random_{o}" for o in ("orig", "rev") for s in "ab"]

FROZEN = {
    "runs/bias18/train/raw.csv": "f7a8490a35001a644bd22455f7197a4d353e448d4f2a4d422ac61763ffa3e340",
    "runs/bias18/train/run.json": "883736b6a71f8ff28c9eddbcb12810e11c84aa6f577ee1f634ee0fbc48d1132a",
    "runs/test/run.json": "8682663440e8d8799a3862c41c828324479e2401ccf39685cb5bfb736306da15",
    "runs/train/raw.csv": "03909231cb871e7f8a05ae5861befec6774ea32b56ec6abb5ffe89cf3f8fba07",
}


def overlap(rows, ref):
    if len(ref) != 6 or len(rows) < 6 or len({r["id"] for r in ref}) != 6:
        raise ValueError("Expected six distinct reference pairs")
    errors = []
    for x, y in zip(rows[:6], ref):
        if any(x[k] != y[k] for k in ("id", "cat", "dog")):
            raise ValueError("Overlap identity mismatch")
        for side in "ab":
            delta = abs(float(x[f"{side}_random_orig"]) - float(y[f"{side}_random"]))
            if not math.isfinite(delta) or delta > PLAN["tolerance"]:
                raise ValueError(f"Random overlap failed: {x['id']} {side} {delta}")
            errors.append(delta)
    return max(errors)


def mask(unit):
    from routegap.data import select

    return select("random", 16, int(unit["seed"]))


def validate_prefix(rows, us):
    for x, u in zip(rows, us):
        if str(x["seed"]) != str(u["seed"]) or x["indices"] != " ".join(
            map(str, mask(u))
        ):
            raise ValueError("Seed or mask mismatch")
        if not all(math.isfinite(float(x[k])) for k in FIELDS):
            raise ValueError("Nonfinite margin")


def run(full):
    import torch
    from routegap.data import units, images, select
    from routegap.model import Engine
    from routegap.provenance import verify_model
    from validate import run as validate
    import numpy as np, random

    verify_model()
    torch.set_num_threads(2)
    torch.manual_seed(173)
    np.random.seed(173)
    random.seed(173)
    torch.use_deterministic_algorithms(True)
    base = json.loads(Path("runs/test/run.json").read_text())
    if (
        base["dataset_sha256"] != validate()
        or base["config"] != PLAN
        or any(digest(Path(k)) != v for k, v in base["code_sha256"].items())
    ):
        raise ValueError("Frozen base mismatch")
    for file, h in FROZEN.items():
        if digest(Path(file)) != h:
            raise ValueError("Changed v22 input: " + file)
    old, ref = read_rows(OLD), read_rows(REF)
    us = units("train")
    if len(old) != 320 or any(
        any(str(u[k]) != r[k] for k in ("id", "cat", "dog", "seed"))
        for u, r in zip(us, old)
    ):
        raise ValueError("Train identity mismatch")
    meta = {
        "schema": 2,
        "source": digest(Path(__file__)),
        "old": digest(OLD),
        "reference": digest(REF),
        "base_run": base["run_id"],
        "seed_rule": "per_pair",
        "torch": str(torch.__version__),
    }
    rows = resume_rows(ROOT, meta, us, True)
    validate_prefix(rows, us)
    net = Engine("cpu")
    rev = Engine("cpu", reverse=True).ids
    ids = {"orig": net.ids.clone(), "rev": rev}
    saved = json.loads(OLD.with_name("run.json").read_text())["prompt_ids"]
    if {k: v.tolist() for k, v in ids.items()} != saved:
        raise ValueError("Prompt mismatch")
    if len(rows) >= 6:
        overlap(rows, ref)
    with torch.inference_mode():
        for r in us[len(rows) : 320 if full else 6]:
            t = time.monotonic()
            z = net.original(images(r)[:2])
            ix = mask(r)
            row = {k: r[k] for k in ("id", "cat", "dog", "seed")}
            for o, p in ids.items():
                net.ids = p
                sc = net.read(z, ix)
                if not torch.isfinite(sc).all():
                    raise ValueError("Nonfinite logits")
                for j, s in enumerate("ab"):
                    row[f"{s}_random_{o}"] = float(sc[j, 0] - sc[j, 1])
            row["indices"] = " ".join(map(str, ix))
            row["sec"] = time.monotonic() - t
            commit_row(ROOT / "raw.csv", rows, row)
            print(row["id"], flush=True)
            if len(rows) == 6:
                print("Overlap PASS:", overlap(rows, ref), flush=True)
    delta = overlap(rows, ref)
    print("Overlap PASS:", delta)
    if len(rows) == 320:
        validate_prefix(rows, us)
        merged = []
        for a, b in zip(old, rows):
            r = dict(a)
            r.update({k: b[k] for k in FIELDS})
            r["row_sha256"] = signature(r)
            merged.append(r)
        import csv, io

        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=merged[0])
        w.writeheader()
        w.writerows(merged)
        atomic(ROOT / "train_corrected.csv", buf.getvalue())
        atomic(
            ROOT / "report.json",
            json.dumps(
                {
                    "overlap_max_delta": delta,
                    "n": 320,
                    "old_sha256": digest(OLD),
                    "corrected_sha256": digest(ROOT / "train_corrected.csv"),
                    "sec_note": "Original sec retained; new Random timings in raw.csv",
                },
                indent=2,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / ".writer.lock"), timeout=0):
        run(a.full)
