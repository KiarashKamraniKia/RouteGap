"""Secondary offline calibration of the additive contrast. Not a token selector."""

import json, argparse, time
from pathlib import Path
from routegap.storage import writable, read_rows, atomic
from routegap.provenance import SPLIT_HASHES, digest
import torch
from torch import nn
from routegap import PLAN as P
from routegap.stats import require_pilot, evaluate


def features(x):
    a, b = x.unbind(-1)
    return torch.stack((a, b, a * b), dim=-1)


def fit(x, target, vx, vt, out, epochs=200):
    torch.manual_seed(P["seed"])
    avg = features(x).mean(0)
    sd = features(x).std(0, unbiased=False).clamp_min(1e-5)
    model = nn.Linear(3, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.01)
    best = float("inf")
    loss_fn = nn.SmoothL1Loss()
    for ep in range(epochs):
        opt.zero_grad()
        pred = model((features(x) - avg) / sd).squeeze(-1)
        loss = loss_fn(pred, target)
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = loss_fn(model((features(vx) - avg) / sd).squeeze(-1), vt).item()
        if val < best:
            best = val
            torch.save(
                dict(state=model.state_dict(), mean=avg, sd=sd, epoch=ep, loss=val), out
            )
    return best


def predict(path, x):
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = nn.Linear(3, 1)
    m.load_state_dict(c["state"])
    with torch.no_grad():
        return m((features(x) - c["mean"]) / c["sd"]).squeeze(-1)


def load(folder, split):
    if evaluate(folder)["split"] != split:
        raise ValueError("wrong split")
    meta = json.loads((folder / "run.json").read_text())
    args = meta["args"]
    if (
        meta["manifest_sha256"] != SPLIT_HASHES["clean.json"]
        or any(args[k] != v for k, v in P["primary"].items())
        or args["window"] != "all"
        or any(args[k] for k in ("compact", "reverse", "neutral", "texture"))
    ):
        raise ValueError(
            "Probe requires the primary condition and locked clean manifest"
        )
    rows = read_rows(folder / "raw.csv")

    def col(k):
        return torch.tensor([float(r[k]) for r in rows])

    return torch.stack((col("d_10") - col("d_00"), col("d_01") - col("d_00")), 1), col(
        "interaction"
    )


def check_disjoint(root: Path, splits: list[str]) -> None:
    seen = set()
    for split in splits:
        names = {
            r[k]
            for r in read_rows(root / split / "raw.csv")
            for k in ("cat", "dog")
            if r[k]
        }
        if names & seen:
            raise ValueError(f"Probe image leakage into {split}")
        seen.update(names)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs", type=Path)
    ap.add_argument("--test", action="store_true")
    root = writable((a := ap.parse_args()).root)
    require_pilot(root / "pilot")
    out = root / "probe.pt"
    t = time.perf_counter()
    splits = ["pilot", "train", "dev"] + (["test"] if a.test else [])
    check_disjoint(root, splits)
    sources = {s: digest(root / s / "raw.csv") for s in ("train", "dev")}
    if a.test:
        saved = json.loads((root / "probe_dev.json").read_text())
        if saved.get("source_sha256") != sources or saved.get(
            "checkpoint_sha256"
        ) != digest(out):
            raise ValueError("Probe checkpoint or development data provenance mismatch")
        x, y = load(root / "test", "test")
        yp = predict(out, x)
        metrics = dict(
            additive_mae=y.abs().mean().item(),
            calibrated_mae=(y - yp).abs().mean().item(),
        )
    else:
        metrics = dict(
            dev_huber=fit(
                *load(root / "train", "train"), *load(root / "dev", "dev"), out
            )
        )
    metrics.update(source_sha256=sources, checkpoint_sha256=digest(out))
    metrics["seconds"] = time.perf_counter() - t
    atomic(
        root / ("probe_test.json" if a.test else "probe_dev.json"),
        json.dumps(metrics, indent=2),
    )
    print(metrics)
