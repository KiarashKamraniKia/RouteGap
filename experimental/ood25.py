"""Frozen natural-image transfer diagnostic. No policy selection."""

import json, time, random
from pathlib import Path
import numpy as np
import torch
from filelock import FileLock
from routegap import PLAN
from routegap.data import units, images, select
from routegap.model import Engine
from routegap.provenance import digest, verify_model
from routegap.storage import resume_rows, commit_row, atomic

ROOT = Path("runs/ood25")
LOCK = Path("runs/bias23/lock.json")
READS = {
    "far": ("orig", "rev"),
    "near": ("orig", "rev"),
    "uniform": ("orig", "rev"),
    "full": ("orig",),
}


def check_lock():
    cfg = json.loads(LOCK.read_text())
    if (
        digest(LOCK)
        != "2b79397c463962990db292c5049c13b198e19adaf1288570edbd58905161f63b"
    ):
        raise ValueError("Expected v23 frozen decision")
    if cfg["manifest"] != digest(Path("assets/pets/clean.json")) or cfg[
        "train_dev_sha256"
    ] != [
        digest(Path(f))
        for f in ("runs/random23/train_corrected.csv", "runs/bias23/dev/raw.csv")
    ]:
        raise ValueError("Training or split provenance changed")
    return cfg


def check_split(rows, other):
    names = lambda rr: {r[k] for r in rr for k in ("cat", "dog") if k in r}
    breeds = lambda rr: {x.rsplit("_", 1)[0] for x in names(rr)}
    if (
        len(rows) != 200
        or len(names(rows)) != 200
        or any(sum(k in r for r in rows) != 100 for k in ("cat", "dog"))
        or any(("cat" in r) == ("dog" in r) for r in rows)
        or len(breeds(rows)) != 4
        or breeds(rows) & breeds(other)
    ):
        raise ValueError("Invalid held-out split")


def run():
    from validate import run as validate

    verify_model()
    cfg = check_lock()
    base = json.loads(Path("runs/test/run.json").read_text())
    if (
        validate() != base["dataset_sha256"]
        or PLAN != base["config"]
        or any(digest(Path(k)) != v for k, v in base["code_sha256"].items())
    ):
        raise ValueError("Base provenance mismatch")
    us = units("ood")
    check_split(us, [r for s in PLAN["n"] if s != "ood" for r in units(s)])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    random.seed(173)
    np.random.seed(173)
    torch.manual_seed(173)
    net = Engine("cpu")
    ids = {k: torch.tensor(v) for k, v in cfg["prompts"].items()}
    if not torch.equal(ids["orig"], net.ids) or not torch.equal(
        ids["rev"], Engine("cpu", reverse=True).ids
    ):
        raise ValueError("Prompt mismatch")
    meta = dict(
        schema=2,
        split="ood",
        lock=digest(LOCK),
        source=digest(Path(__file__)),
        manifest=cfg["manifest"],
        torch=str(torch.__version__),
        reads={k: list(v) for k, v in READS.items()},
        seed=173,
    )
    rows = resume_rows(ROOT, meta, us, True)
    with torch.inference_mode():
        for u in us[len(rows) :]:
            start = time.monotonic()
            row = {k: u.get(k, "") for k in ("id", "cat", "dog", "seed")}
            z = net.original(images(u)[:2])
            for pol, orders in READS.items():
                idx = select(pol, 64 if pol == "full" else 16, 173)
                for order in orders:
                    net.ids = ids[order]
                    logits = net.read(z, idx)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite output")
                    for side, value in zip(
                        ("natural", "masked"),
                        (logits[:, 0] - logits[:, 1]).tolist(),
                        strict=True,
                    ):
                        row[f"{pol}_{order}_{side}"] = value
            row["sec"] = time.monotonic() - start
            commit_row(ROOT / "raw.csv", rows, row)
            if len(rows) % 50 == 0:
                atomic(
                    ROOT / f"checkpoint_{len(rows)}.csv",
                    (ROOT / "raw.csv").read_bytes().decode(),
                )
            print(u["id"], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with FileLock(str(ROOT / ".writer.lock"), timeout=0):
        run()
