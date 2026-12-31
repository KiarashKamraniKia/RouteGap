"""Verify the frozen scientific environment and external artifact identities."""
from pathlib import Path
import hashlib
import json
import sys
from importlib.metadata import version

SPLIT_HASHES = {
    "splits.json": "087b75b43adcde94a89368ea9d47f45d1d90f89eae088d8aadab48a81a12de68",
    "clean.json": "bd6ec175154ecae199ebd206bb5e1831a92f022935e95fa2171e9ed3e7c2b573",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_model() -> None:
    if sys.version_info[:2] != (3,12):
        raise RuntimeError("Use Python 3.12 for locked inference")
    for line in Path("requirements.txt").read_text().splitlines():
        package, pinned = line.split("==")
        if version(package).split("+")[0] != pinned:
            raise RuntimeError(f"Expected {line}, installed {version(package)}")
    for name, expected in json.loads(Path("configs/downloads.json").read_text()).items():
        if name.startswith("assets/model/") and digest(Path(name)) != expected:
            raise ValueError(f"Frozen model asset mismatch: {name}")
