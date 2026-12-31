"""The local pilot registration anchors configuration and decision thresholds."""
import hashlib
import json
from pathlib import Path
from typing import TypedDict


class Plan(TypedDict):
    project: str
    seed: int
    model: str
    revision: str
    prompt: str
    reverse: str
    n: dict[str, int]
    ood_breeds: list[int]
    primary: dict[str, str | int]
    bootstrap: int
    full_ba: float
    full_joint: float
    signal: float
    rank: float
    min_abs_interaction: float
    alpha: float
    tolerance: float


def load_plan() -> Plan:
    root = Path(__file__).resolve().parents[1]
    for line in (root / "results/lock.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith(("configs/", "docs/")):
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Local registration mismatch: {name}")
    return json.loads((root / "configs/plan.json").read_text())


PLAN = load_plan()
