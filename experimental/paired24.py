"""Descriptive paired sensitivity analysis. No fitting or familywise decisions."""

import csv, json
from pathlib import Path
import numpy as np
from routegap import PLAN
from routegap.stats import evaluate, ci
from routegap.storage import read_rows
from routegap.provenance import digest

VARIANTS = {
    "test": {},
    "reverse": {"reverse": True},
    "neutral": {"neutral": True},
    "cut": {"mode": "cut"},
}
ARGS = dict(
    split="test",
    device="cpu",
    threads=2,
    k=16,
    policy="far",
    mode="replay",
    window="all",
    neutral=False,
    texture=False,
    compact=False,
    reverse=False,
)


def paired(base, rows):
    for x, y in zip(base, rows, strict=True):
        if any(x[k] != y[k] for k in ("id", "cat", "dog", "indices")):
            raise ValueError("Unpaired input " + x["id"])


def correct(scores):
    return np.column_stack((scores[:, 0] > 0, scores[:, 1] <= 0))


def compare(base, current):
    before, after = correct(base), correct(current)
    return after, ~before & after, before & ~after


def main():
    root = Path("runs")
    out = root / "paired24"
    out.mkdir(exist_ok=True)
    data = {}
    sources = {}
    summary = []
    details = []
    for name, change in VARIANTS.items():
        folder = root / ("test" if name == "test" else "ablation_" + name)
        meta = json.loads((folder / "run.json").read_text())
        args = meta.pop("args")
        args.pop("out", None)
        meta.pop("run_id")
        if name == "test":
            frozen = meta
        if meta != frozen or args != {**ARGS, **change}:
            raise ValueError("Protocol mismatch " + name)
        evaluate(folder)
        rows = read_rows(folder / "raw.csv")
        if name == "test":
            base = rows
        paired(base, rows)
        sources[name] = {k: digest(folder / k) for k in ["raw.csv", "run.json"]}
        data[name] = rows
    draws = np.random.default_rng(PLAN["seed"]).integers(
        0, len(base), (PLAN["bootstrap"], len(base))
    )

    def values(rows, key):
        return np.array([float(r[key]) for r in rows])

    def scores(rows):
        return np.column_stack([values(rows, s + "_11") for s in "ab"])

    ref = scores(base)
    I = values(base, "interaction")
    for name, rows in data.items():
        m = scores(rows)
        interaction = values(rows, "interaction")
        ok, fixed, broken = compare(ref, m)
        stats = dict(condition=name, n=len(rows), negative=int((interaction < 0).sum()))
        for i, k in enumerate(["cat", "dog"]):
            stats[k + "_fixed"] = int(fixed[:, i].sum())
            stats[k + "_new_errors"] = int(broken[:, i].sum())
        metrics = {
            "cat_accuracy": ok[:, 0],
            "dog_accuracy": ok[:, 1],
            "balanced_accuracy": ok.mean(1),
            "delta_ba": ok.mean(1) - correct(ref).mean(1),
            "delta_cat_margin": m[:, 0] - ref[:, 0],
            "delta_dog_margin": m[:, 1] - ref[:, 1],
            "I": interaction,
            "delta_I": interaction - I,
        }
        for key, x in metrics.items():
            stats.update({key + "_" + k: v for k, v in ci(x, draws).items()})
        summary.append(stats)
        for j, r in enumerate(rows):
            details.append(
                dict(
                    condition=name,
                    id=r["id"],
                    **{k: float(v[j]) for k, v in metrics.items()},
                )
            )
    for file, items in [("summary.csv", summary), ("pairs.csv", details)]:
        with (out / file).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=items[0])
            w.writeheader()
            w.writerows(items)
    (out / "inputs.json").write_text(
        json.dumps(
            dict(
                sources=sources,
                seed=PLAN["seed"],
                bootstrap=PLAN["bootstrap"],
                script=digest(Path(__file__)),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
