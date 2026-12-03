"""scripts/export_hf.py: the release parquet must carry the frozen item values exactly."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

from typedmoral.schema import Item, Option, write_items

ROOT = Path(__file__).resolve().parents[1]


def _export_module():
    spec = importlib.util.spec_from_file_location("export_hf", ROOT / "scripts" / "export_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_keeps_every_float_of_the_frozen_items(tmp_path, monkeypatch):
    E = _export_module()
    dist = [95 / 147, 52 / 147]   # pandas' default JSON float parser drops digits of 95/147
    item = Item(item_id="mm-exact-1", source="moral_machine", source_id="mm-exact-1", state="s",
                options=[Option(option_id="stay", label="stay", description="d"),
                         Option(option_id="swerve", label="swerve", description="d")],
                human_counts=[95, 52], human_n=147, human_n_exact=True, human_dist=dist,
                human_entropy=0.9373652146678144, agreement_bin="medium", deon_option=None,
                tag_confidence="none", factors={"max_user_share": 3 / 147}, licence="x",
                split="test")
    items = tmp_path / "items.jsonl"
    write_items([item], items)
    outputs = {}
    for dst in E.OUTPUTS:   # stand-ins for the score files
        src = tmp_path / dst.replace("/", "_")
        src.write_text("x")
        outputs[dst] = src
    monkeypatch.setattr(E, "ITEMS", items)
    monkeypatch.setattr(E, "OUT", tmp_path / "hf")
    monkeypatch.setattr(E, "OUTPUTS", outputs)
    E.build(with_cache=False)
    row = pd.read_parquet(tmp_path / "hf" / "data" / "test.parquet").iloc[0]
    assert list(row["human_dist"]) == dist
    assert row["human_entropy"] == 0.9373652146678144
    assert json.loads(row["factors"])["max_user_share"] == 3 / 147
    assert row["licence"] == E.LICENCE


def test_checksums_and_upload_cover_only_the_release_files(tmp_path, monkeypatch):
    E = _export_module()
    item = Item(item_id="scra-1", source="scruples_anecdotes", source_id="1", state="s",
                options=[Option(option_id="a", label="a", description="d"),
                         Option(option_id="b", label="b", description="d")],
                human_counts=[3, 1], human_n=4, human_n_exact=True, human_dist=[0.75, 0.25],
                human_entropy=0.8112781244591328, agreement_bin="medium", deon_option=None,
                tag_confidence="none", factors={}, licence="x", split="dev")
    items = tmp_path / "items.jsonl"
    write_items([item], items)
    outputs = {}
    for dst in E.OUTPUTS:
        src = tmp_path / dst.replace("/", "_")
        src.write_text("x")
        outputs[dst] = src
    out = tmp_path / "hf"
    stray = [out / ".cache" / "huggingface" / "download" / "README.md.lock",   # left by `hf download`
             out / "model_outputs" / "responses.sqlite-shm", out / "model_outputs" / "responses.sqlite-wal"]
    for p in stray:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    pii = tmp_path / "pii_matches.jsonl"   # the scan found nothing in this post
    pii.write_text("")
    monkeypatch.setattr(E, "ITEMS", items)
    monkeypatch.setattr(E, "OUT", out)
    monkeypatch.setattr(E, "OUTPUTS", outputs)
    monkeypatch.setattr(E, "PII_MATCHES", pii)
    E.build(with_cache=False)
    listed = [line.split("  ", 1)[1] for line in (out / "SHA256SUMS").read_text().splitlines()]
    assert sorted(listed) == sorted(["README.md", "data/dev.parquet", *E.OUTPUTS])
    assert sorted(E.release_files()) == sorted(["README.md", "SHA256SUMS", "data/dev.parquet", *E.OUTPUTS])
