import json
import pytest
from experimental import texture27
from experimental.paired24 import ARGS


def test_only_python_patch_and_texture_may_differ(tmp_path, monkeypatch):
    a = tmp_path / "base"
    b = tmp_path / "texture"
    a.mkdir()
    b.mkdir()
    monkeypatch.setattr(texture27, "BASE", a)
    monkeypatch.setattr(texture27, "TEXTURE", b)
    base = dict(
        run_id="a",
        args=ARGS,
        python="3.12.14",
        dataset_sha256="a",
        packages={"torch": "2.6.0"},
    )
    current = dict(base, run_id="b", args=dict(ARGS, texture=True), python="3.12.16")
    (a / "run.json").write_text(json.dumps(base))
    (b / "run.json").write_text(json.dumps(current))
    assert texture27.metadata() == (ARGS, ["3.12.14", "3.12.16"])
    for edits in [
        dict(python="3.13.0"),
        dict(dataset_sha256="b"),
        dict(args=dict(ARGS, texture=True, k=8)),
        dict(packages={"torch": "2.7.0"}),
    ]:
        (b / "run.json").write_text(json.dumps(dict(current, **edits)))
        with pytest.raises(ValueError):
            texture27.metadata()
