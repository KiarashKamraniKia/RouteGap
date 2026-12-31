"""Fixed secondary family, paired two-sided sign-flip tests with Holm correction."""

import argparse, subprocess, sys, csv, json
from pathlib import Path
from routegap.storage import writable
import numpy as np
from routegap.stats import require_pilot, evaluate
from routegap import PLAN

SPECS = {
    "near": ["--policy", "near"],
    "outside": ["--policy", "outside"],
    "cut": ["--mode", "cut"],
    "compact": ["--compact"],
    "reverse": ["--reverse"],
    "small": ["--k", "8"],
    "large": ["--k", "20"],
    "texture": ["--texture"],
    "neutral": ["--neutral"],
    "early": ["--window", "early"],
    "late": ["--window", "late"],
}


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    vals = np.empty_like(p, dtype=float)
    vals[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return vals


def compare(diff):
    rng = np.random.default_rng(PLAN["seed"])
    count = 0
    for _ in range(100):
        s = rng.choice([-1, 1], (100, len(diff)))
        count += np.count_nonzero(abs((s * diff).mean(axis=1)) >= abs(np.mean(diff)))
    return (count + 1) / 10001


def outcome(folder):
    with (folder / "raw.csv").open() as f:
        return np.array([float(r["interaction"]) for r in csv.DictReader(f)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--root", type=Path, default=Path("runs"))
    a = ap.parse_args()
    root = writable(a.root)
    require_pilot(root / "pilot")
    primary = root / "test"
    baseline = json.loads((primary / "run.json").read_text())
    args = baseline["args"]
    if (
        evaluate(primary)["split"] != "test"
        or any(args[k] != v for k, v in PLAN["primary"].items())
        or args["window"] != "all"
        or any(args[k] for k in ("compact", "reverse", "neutral", "texture"))
    ):
        raise ValueError("Expected locked primary test as ablation comparator")
    if a.device != args["device"]:
        raise ValueError("Ablations must use the primary device")
    x = outcome(primary)
    rows = []
    for name, spec in SPECS.items():
        folder = root / ("ablation_" + name)
        subprocess.run(
            [
                sys.executable,
                "run_pilot.py",
                "--split",
                "test",
                "--resume",
                "--device",
                a.device,
                "--threads",
                str(args["threads"]),
                "--out",
                str(folder),
                *spec,
            ],
            check=True,
        )
        r = evaluate(folder)
        other = json.loads((folder / "run.json").read_text())
        if any(
            other.get(k) != baseline.get(k)
            for k in (
                "manifest_sha256",
                "dataset_sha256",
                "code_sha256",
                "packages",
                "device",
            )
        ):
            raise ValueError("Ablation provenance mismatch")
        with (folder / "raw.csv").open() as left, (primary / "raw.csv").open() as right:
            for arow, brow in zip(
                csv.DictReader(left), csv.DictReader(right), strict=True
            ):
                if any(arow[k] != brow[k] for k in ("id", "cat", "dog")):
                    raise ValueError("Unpaired ablation comparison")
        diff = outcome(folder) - x
        rows.append([name, r["interaction"]["mean"], float(diff.mean()), compare(diff)])
    with (root / "sensitivity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "interaction", "change", "p_signflip", "p_holm"])
        for row, h in zip(rows, holm([r[-1] for r in rows])):
            w.writerow(row + [h])
