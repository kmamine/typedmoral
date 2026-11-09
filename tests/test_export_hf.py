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
