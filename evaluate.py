import argparse, csv, json
from pathlib import Path
from routegap.storage import writable
from routegap.stats import evaluate


def main(d):
    d = writable(Path(d))
    r = evaluate(d)
    (d / "summary.json").write_text(json.dumps(r, indent=2))
    with (d / "table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "metric", "mean", "lo95", "hi95"])
        for k, m in r["methods"].items():
            for met, v in m.items():
                if isinstance(v, dict):
                    w.writerow([k, met, *v.values()])
        for k in ("interaction", "route10", "route01", "conditional10"):
            w.writerow(["paired", k, *r[k].values()])
    print(r["split"], r["n"], r["decision"], r["interaction"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    main(p.parse_args().folder)
