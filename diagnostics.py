"""Post-pilot stress checks and small real-data pipeline check. No confirmatory data."""

import argparse, csv, json, torch, os, random
from filelock import FileLock
from routegap.storage import resume_rows, commit_row, atomic
from routegap.provenance import digest, verify_model
from validate import run as validate_data
from pathlib import Path
from routegap.storage import writable
import numpy as np
from types import SimpleNamespace
from routegap import PLAN as P
from routegap.stats import require_pilot, ci
from routegap.data import units
from routegap.model import Engine
from run_pilot import compute
from train import fit, predict


def experiment(split, count, mode, reverse, dest, device, pilot, dataset_hash):
    a = SimpleNamespace(
        k=16,
        mode=mode,
        policy="far",
        texture=False,
        compact=False,
        neutral=False,
        window="all",
    )
    out = dest / (split + ".csv")
    units_to_run = units(split)[:count]
    journal = dest / split
    journal.mkdir(exist_ok=True)
    metadata = {
        "schema": 2,
        "split": split,
        "count": count,
        "mode": mode,
        "reverse": reverse,
        "device": device,
        "torch": str(torch.__version__),
        "plan": P,
        "dataset": dataset_hash,
        "threads": torch.get_num_threads(),
        "pilot_sha256": digest(pilot / "raw.csv"),
        "code": {
            str(path): digest(path)
            for path in [
                Path("diagnostics.py"),
                Path("run_pilot.py"),
                *sorted(Path("routegap").glob("*.py")),
            ]
        },
    }
    t = resume_rows(journal, metadata, units_to_run, True)
    if len(t) < len(units_to_run):
        net = Engine(device, reverse)
    with torch.inference_mode():
        for unit in units_to_run[len(t) :]:
            value = compute(net, unit, a, True)
            commit_row(journal / "raw.csv", t, value)
            print(unit["id"], round(value["sec"], 2), flush=True)
    atomic(out, (journal / "raw.csv").read_text())

    def col(k):
        return np.array([float(v[k]) for v in t])

    if split == "pilot":
        with (pilot / "raw.csv").open() as f:
            primary = list(csv.DictReader(f))[:count]
        if any(
            any(left[k] != right[k] for k in ("id", "cat", "dog"))
            for left, right in zip(primary, t, strict=True)
        ):
            raise ValueError("paired linkage")
        ref = np.array([float(r["interaction"]) for r in primary])
        ix = col("interaction")
        draws = np.random.default_rng(P["seed"]).integers(count, size=(10000, count))
        return dict(
            n=count,
            mode=mode,
            reverse=reverse,
            interaction=ci(ix, draws),
            same_prefix_original=ci(ref, draws),
            paired_change=ci(ix - ref, draws),
            cat_acc=float(np.mean(col("a_11") > 0)),
            dog_acc=float(np.mean(col("b_11") <= 0)),
            max_null=float(max(col("null_err"))),
        )
    return (
        torch.tensor(
            np.stack([col("d_10") - col("d_00"), col("d_01") - col("d_00")], 1),
            dtype=torch.float32,
        ),
        torch.tensor(col("interaction"), dtype=torch.float32),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("condition", choices=["cut", "reverse", "probe"])
    p.add_argument("--pilot", default="results/pilot", type=Path)
    p.add_argument("--root", default="runs/checks", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(P["seed"])
    random.seed(P["seed"])
    np.random.seed(P["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(a.threads)
    pilot = a.pilot
    require_pilot(pilot)
    dest = writable(a.root / a.condition)
    dest.mkdir(parents=True, exist_ok=True)
    verify_model()
    dataset_hash = validate_data()
    with FileLock(str(dest / ".writer.lock"), timeout=0):
        for existing in dest.glob("*.csv"):
            if not (dest / existing.stem / "run.json").is_file():
                raise ValueError("Legacy diagnostic CSV present; use a fresh --root")
        if a.condition == "probe":
            tr = experiment(
                "train", 16, "replay", False, dest, a.device, pilot, dataset_hash
            )
            dev = experiment(
                "dev", 8, "replay", False, dest, a.device, pilot, dataset_hash
            )
            path = dest / "mini.pt"
            loss = fit(*tr, *dev, path)
            s = dict(
                train_n=16,
                dev_n=8,
                dev_huber=loss,
                checkpoint_verified=bool(predict(path, dev[0]).isfinite().all()),
            )
        else:
            s = experiment(
                "pilot",
                16,
                "cut" if a.condition == "cut" else "replay",
                a.condition == "reverse",
                dest,
                a.device,
                pilot,
                dataset_hash,
            )
        atomic(dest / "summary.json", json.dumps(s, indent=2))
        print(s)
