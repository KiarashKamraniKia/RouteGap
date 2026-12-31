"""Post-pilot robustness checks. Pair, not image, is the sampling unit."""

import csv, json, argparse
import numpy as np
from pathlib import Path
from routegap.storage import writable
from scipy.special import expit
from routegap import PLAN
from routegap.stats import evaluate, ci


def summary(folder):
    if evaluate(folder)["split"] == "ood":
        raise ValueError("Animal-pair metric only")
    with (folder / "raw.csv").open() as f:
        r = list(csv.DictReader(f))
    n = len(r)
    rng = np.random.default_rng(PLAN["seed"])
    B = 10000
    draws = rng.integers(n, size=(B, n))
    x = np.array([float(v["interaction"]) for v in r])

    def p(cell):
        return np.array(
            [expit(float(v["a_" + cell])) - expit(float(v["b_" + cell])) for v in r]
        )

    i = p("11") - p("01") - p("10") + p("00")
    result = {
        "n": n,
        "negative_pairs": int((x < 0).sum()),
        "probability_contrast": ci(i, draws),
    }
    ids = []
    for s in ["cat", "dog"]:
        breeds, ix = np.unique([v[s].rsplit("_", 1)[0] for v in r], return_inverse=True)
        ids.append(ix)
        leave = [float(x[ix != k].mean()) for k in range(len(breeds))]
        result[s + "_breed"] = {
            "count": len(breeds),
            "leave_one_out_range": [min(leave), max(leave)],
        }
    # Multiway Bayesian reweighting as sensitivity only, not a frequentist CI.
    a, b = ids
    w = (
        rng.exponential(1, (B, a.max() + 1))[:, a]
        * rng.exponential(1, (B, b.max() + 1))[:, b]
    )
    result["breed_reweight_025_975"] = np.quantile(
        (w @ x) / w.sum(axis=1), [0.025, 0.975]
    ).tolist()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    writable(a.folder)
    v = summary(a.folder)
    (a.folder / "sensitivity.json").write_text(json.dumps(v, indent=2))
    print(v)
