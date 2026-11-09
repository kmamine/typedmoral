"""Build the Hugging Face release of TypedMoral in release/hf/ and optionally upload it.

The item file is copied field for field into one parquet file per split. `factors` differs by
source, so it is stored as a JSON string. Every item carries the release licence (CC BY-NC-SA 4.0,
required by MoralExceptQA's share-alike term; the other sources are reused with their authors'
permission). Model outputs (score tables, the response cache and the positive-control
predictions) go under model_outputs/ so every table can be regenerated without model calls.

    PYTHONPATH=src .venv/Scripts/python scripts/export_hf.py [--upload REPO_ID]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

from typedmoral.schema import read_items

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
OUT = ROOT / "release" / "hf"
LICENCE = "CC BY-NC-SA 4.0"
OUTPUTS = {
    "model_outputs/item_scores_test.parquet": ROOT / "outputs/scores/item_scores.parquet",
    "model_outputs/item_scores_dev.parquet": ROOT / "outputs/scores/dev/item_scores.parquet",
    "model_outputs/item_scores_test_ablations.parquet": ROOT / "outputs/scores/ext/test/item_scores.parquet",
    "model_outputs/positive_control_preds.jsonl": ROOT / "outputs/positive_control/preds.jsonl",
}
CACHE = ROOT / "outputs/cache/responses.sqlite"


def build(with_cache: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # read_items keeps every float as frozen; pandas' default JSON float parser drops digits
    d = pd.DataFrame([it.model_dump() for it in read_items(ITEMS)])
    d["factors"] = [json.dumps(f, sort_keys=True) for f in d["factors"]]
    d["licence"] = LICENCE
    (OUT / "data").mkdir(exist_ok=True)
    for split, g in d.groupby("split"):
        g.reset_index(drop=True).to_parquet(OUT / "data" / f"{split}.parquet", index=False)
    for dst, src in OUTPUTS.items():
        (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, OUT / dst)
    if with_cache:
        with sqlite3.connect(CACHE) as c:   # fold the WAL in so the copy is complete
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        shutil.copyfile(CACHE, OUT / "model_outputs" / "responses.sqlite")
    shutil.copyfile(ROOT / "release" / "DATASET_CARD.md", OUT / "README.md")
    sums = {p.relative_to(OUT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"}
    (OUT / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in sums.items()), encoding="utf-8")
    print(f"[export] {len(d)} items, {len(sums)} files in {OUT}")


def upload(repo_id: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=OUT,
                      commit_message="TypedMoral v0.1")
    print(f"[export] uploaded to https://huggingface.co/datasets/{repo_id} (private)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-cache", action="store_true", help="leave out the 1.7 GB response cache")
    ap.add_argument("--upload", metavar="REPO_ID", help="create the private dataset repo and upload")
    a = ap.parse_args()
    build(with_cache=not a.no_cache)
    if a.upload:
        upload(a.upload)


if __name__ == "__main__":
    main()
