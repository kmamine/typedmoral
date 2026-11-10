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
SIDE_FILES = (".sqlite-shm", ".sqlite-wal")   # SQLite opens these next to a database it reads


def release_files() -> list[str]:
    """Paths under OUT that make up the release: the card, SHA256SUMS, the split parquet files and
    model_outputs/. Hidden paths (the `hf download` cache, .gitattributes, which the Hub manages)
    and SQLite side files are left out of the checksums and the upload."""
    return [p.relative_to(OUT).as_posix() for p in sorted(OUT.rglob("*"))
            if p.is_file() and not p.relative_to(OUT).parts[0].startswith(".")
            and not p.name.endswith(SIDE_FILES)]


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
    sums = {rel: _sha256(OUT / rel) for rel in release_files() if rel != "SHA256SUMS"}
    (OUT / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in sums.items()), encoding="utf-8")
    print(f"[export] {len(d)} items, {len(sums)} files in {OUT}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:   # the cache is gigabytes: hash it in chunks
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def upload(repo_id: str, message: str = "TypedMoral v0.1") -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=OUT,
                      allow_patterns=release_files(), commit_message=message)
    print(f"[export] uploaded to https://huggingface.co/datasets/{repo_id} (private)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-cache", action="store_true", help="leave out the response cache (about 2.6 GB)")
    ap.add_argument("--upload", metavar="REPO_ID", help="create the private dataset repo and upload")
    ap.add_argument("--message", default="TypedMoral v0.1", help="commit message of the upload")
    a = ap.parse_args()
    build(with_cache=not a.no_cache)
    if a.upload:
        upload(a.upload, a.message)


if __name__ == "__main__":
    main()
