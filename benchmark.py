"""Timed physical sequence reduction. Warm up first. No interventions in the deployable timing."""

import argparse, time, statistics, json, torch, numpy as np
from pathlib import Path
from routegap.storage import writable
from routegap.model import Engine
from routegap.data import images, select, units

p = argparse.ArgumentParser()
p.add_argument("--device", default="cpu")
p.add_argument("--reps", default=20, type=int)
p.add_argument("--warmup", default=3, type=int)
p.add_argument("--output", default="runs/bench.json")
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
from routegap.provenance import verify_model
from validate import run as validate_data

o = writable(Path(a.output))
if a.reps < 1 or a.warmup < 0 or a.threads < 1:
    p.error("Invalid repetition, warmup or thread count")
verify_model()
validate_data()
torch.set_num_threads(a.threads)
net = Engine(a.device)
gpu = net.device.type == "cuda"


def now():
    if gpu:
        torch.cuda.synchronize()
    return time.perf_counter()


def summary(v):
    return {"median_ms": statistics.median(v), "p95_ms": float(np.percentile(v, 95))}


results = {}
with torch.inference_mode():
    x = images(units("smoke")[0])[:1].to(net.device)
    for name in ["full", "far", "uniform"]:
        samples = []
        for i in range(a.warmup + a.reps):
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            t = now()
            z = net.original(x)
            u = now()
            idx = select(name, 16)
            v = now()
            ans = net.read(z, idx)
            w = now()
            if i >= a.warmup:
                samples.append(
                    [(j - h) * 1000 for h, j in [(t, u), (u, v), (v, w), (t, w)]]
                )
            del z, ans
        info = {
            key: summary(col)
            for key, col in zip(
                ["encoder_connector", "select", "pack_prefill", "total"], zip(*samples)
            )
        }
        info.update(
            length=len(net.ids) - 64 + len(idx),
            visual=len(idx),
            samples_ms=samples,
            images_per_second=1000 / np.mean(samples, axis=0)[-1],
            peak_allocated_last_bytes=torch.cuda.max_memory_allocated()
            if gpu
            else None,
        )
        results[name] = info
r = {
    "args": vars(a),
    "device_name": torch.cuda.get_device_name() if gpu else "CPU",
    "boundary": "normalized device image through first two candidate logits, batch 1, includes gather, no disk/decode",
    "results": results,
}
o.parent.mkdir(exist_ok=True, parents=True)
o.write_text(json.dumps(r, indent=2))
print(o)
