"""Portable, single-writer run snapshots. All scientific data stays in plain CSV."""
import csv
import hashlib
import io
import json
import os
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def writable(path: Path) -> Path:
    """Reject writes under either historical evidence directory."""
    path = Path(path).resolve()
    for folder in ("results", "reference"):
        if path.is_relative_to(ROOT / folder):
            raise ValueError(f"Historical evidence is read-only: {path}")
    return path


def atomic(path: Path, data: str) -> None:
    path = writable(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8", newline="") as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def signature(row: dict) -> str:
    fields = {k: str(v) for k, v in row.items() if k != "row_sha256"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, strict=True)
        keys = reader.fieldnames or []
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Missing or repeated CSV column")
        rows = list(reader)
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Incomplete or excess CSV fields")
        if "row_sha256" in row and row["row_sha256"] != signature(row):
            raise ValueError(f"Row digest mismatch: {row.get('id')}")
    return rows


def resume_rows(folder: Path, metadata: dict, units: list, resume: bool) -> list[dict]:
    info, raw = folder / "run.json", folder / "raw.csv"
    if info.exists():
        saved = json.loads(info.read_text())
        if not resume or saved.get("run_id") is None or saved.get("schema") != 2:
            raise ValueError("Use a fresh output directory or --resume a v2 run")
        if {k:v for k,v in saved.items() if k != "run_id"} != metadata:
            raise ValueError("Resume metadata mismatch")
    else:
        if any(p.name != ".writer.lock" for p in folder.iterdir()):
            raise ValueError("Output directory contains unrelated or orphaned files")
        atomic(info, json.dumps(dict(metadata, run_id=str(uuid.uuid4())), indent=2))
    rows = read_rows(raw) if raw.exists() else []
    if raw.exists() and not rows:
        raise ValueError("Unexpected empty raw file")
    ids = [r["id"] for r in rows]
    if ids != [u["id"] for u in units[:len(rows)]] or len(set(ids)) != len(ids):
        raise ValueError("Duplicate or unexpected unit in resume prefix")
    for row, unit in zip(rows, units):
        if "row_sha256" not in row or any(row[k] != unit.get(k,"") for k in ("cat","dog")):
            raise ValueError("Row schema or manifest linkage mismatch")
    return rows


def commit_row(path: Path, rows: list[dict], row: dict) -> None:
    """Replace the entire snapshot after each unit (at most 600 rows)."""
    row = dict(row, row_sha256=signature(row))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=row)
    writer.writeheader()
    writer.writerows(rows)
    writer.writerow(row)
    atomic(path, buffer.getvalue())
    rows.append(row)
