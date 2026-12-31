"""Estimate paired effects with the same class-stratified draws for all policies."""

import csv, json
from pathlib import Path
import numpy as np
from routegap.storage import read_rows
from routegap.stats import ci
from experimental import ood25 as run


def signed_change(natural, masked, cat):
    return np.where(cat, 1, -1) * (natural - masked)


def draws_for(cat, n=10000):
    rng = np.random.default_rng(173)
    return np.hstack(
        [
            rng.choice(ids, (n, len(ids)))
            for ids in (np.flatnonzero(cat), np.flatnonzero(~cat))
        ]
    )


def margin(rows, p, o, side):
    if o == "mean":
        return (margin(rows, p, "orig", side) + margin(rows, p, "rev", side)) / 2
    values = np.array([float(r[f"{p}_{o}_{side}"]) for r in rows])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite score")
    return values


def export(name, items):
    with (run.ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)


def main():
    cfg = run.check_lock()
    meta = json.loads((run.ROOT / "run.json").read_text())
    if (
        meta["lock"] != run.digest(run.LOCK)
        or meta["source"] != run.digest(Path(run.__file__))
        or meta["manifest"] != cfg["manifest"]
    ):
        raise ValueError("Run provenance mismatch")
    rows = read_rows(run.ROOT / "raw.csv")
    for x, u in zip(rows, run.units("ood"), strict=True):
        if not x.get("row_sha256") or any(
            x[k] != str(u.get(k, "")) for k in ("id", "cat", "dog", "seed")
        ):
            raise ValueError("Invalid row identity")
    cat = np.array([bool(x["cat"]) for x in rows])
    breed = np.array([(r["cat"] or r["dog"]).rsplit("_", 1)[0] for r in rows])
    draws = draws_for(cat)
    summary = []
    by_breed = []
    details = []
    methods = [(p + "_orig", p, "orig", 0.0) for p in run.READS]
    methods.extend(
        (group, x["policy"], x["order"], x["threshold"])
        for group, x in cfg["picks"].items()
    )
    for name, p, o, t in methods:
        natural, masked = [margin(rows, p, o, side) for side in ("natural", "masked")]
        baseline = (margin(rows, p, "orig", "natural") > 0) == cat
        ok = (natural > t) == cat
        covered = (masked > t) == cat
        change = signed_change(natural, masked, cat)
        row = dict(
            method=name,
            policy=p,
            order=o,
            threshold=t,
            reads=2 if o == "mean" else 1,
            cat_correct=int(ok[cat].sum()),
            dog_correct=int(ok[~cat].sum()),
            fixed=int((~baseline & ok).sum()),
            new_errors=int((baseline & ~ok).sum()),
        )
        for key, v in dict(
            signed_change=change,
            ba=ok,
            masked_ba=covered,
            gain=ok.astype(int) - baseline,
        ).items():
            row.update({key + "_" + k: x for k, x in ci(v, draws).items()})
        summary.append(row)
        for b in sorted(set(breed)):
            sel = breed == b
            by_breed.append(
                dict(
                    method=name,
                    breed=b,
                    n=int(sel.sum()),
                    correct=int(ok[sel].sum()),
                    masked_correct=int(covered[sel].sum()),
                    signed_change=float(change[sel].mean()),
                )
            )
        for i, r in enumerate(rows):
            details.append(
                dict(
                    id=r["id"],
                    method=name,
                    natural=natural[i],
                    masked=masked[i],
                    signed_change=change[i],
                    correct=int(ok[i]),
                    masked_correct=int(covered[i]),
                )
            )
    export("summary.csv", summary)
    export("breeds.csv", by_breed)
    export("effects.csv", details)


if __name__ == "__main__":
    main()
