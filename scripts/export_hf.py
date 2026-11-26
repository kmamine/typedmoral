"""Build the Hugging Face release of TypedMoral in release/hf/ and optionally upload it.

The item file is copied field for field into one parquet file per split. `factors` differs by
source, so it is stored as a JSON string. Every item carries the release licence (CC BY-NC-SA 4.0,
required by MoralExceptQA's share-alike term; the other sources are reused with their authors'
permission). Model outputs (score tables, the response cache and the positive-control
predictions) go under model_outputs/ so every table can be regenerated without model calls.

Names of private people and email addresses in the Reddit-derived Scruples anecdotes are replaced
by "[NAME]" and "[EMAIL]" in the released copy (scripts/pii_mask.py, built from the scan in
outputs/pii/): in `state` (flagged by the `pii_masked` column) and in the request and response of
every cache row about those posts. Web links are kept. outputs/cache itself is never changed; the
models were run on the original text.

    PYTHONPATH=src .venv/Scripts/python scripts/export_hf.py [--out DIR] [--upload REPO_ID]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from typedmoral.config import load_study_config
from typedmoral.render import EXTENSION_VARIANTS
from typedmoral.schema import read_items

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pii_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
OUT = ROOT / "release" / "hf"
LICENCE = "CC BY-NC-SA 4.0"
OUTPUTS = {
    "model_outputs/item_scores_test.parquet": ROOT / "outputs/scores/item_scores.parquet",
    "model_outputs/item_scores_dev.parquet": ROOT / "outputs/scores/dev/item_scores.parquet",
    "model_outputs/item_scores_test_ablations.parquet": ROOT / "outputs/scores/ext/test/item_scores.parquet",
    "model_outputs/positive_control_preds.jsonl": ROOT / "outputs/positive_control/preds.jsonl",
    "model_outputs/item_scores_dev_checks.parquet": ROOT / "outputs/scores/checks/item_scores.parquet",
}
CACHE = ROOT / "outputs/cache/responses.sqlite"
SIDE_FILES = (".sqlite-shm", ".sqlite-wal")   # SQLite opens these next to a database it reads
PII_MATCHES = pii_mask.MATCHES
STUDY = ROOT / "config" / "study.yaml"


def release_files(out: Path | None = None) -> list[str]:
    """Paths under `out` (default OUT) that make up the release: the card, SHA256SUMS, the split
    parquet files and model_outputs/. Hidden paths (the `hf download` cache, .gitattributes, which
    the Hub manages) and SQLite side files are left out of the checksums and the upload."""
    out = OUT if out is None else Path(out)
    return [p.relative_to(out).as_posix() for p in sorted(out.rglob("*"))
            if p.is_file() and not p.relative_to(out).parts[0].startswith(".")
            and not p.name.endswith(SIDE_FILES)]


def build(with_cache: bool, out: Path | None = None) -> None:
    out = OUT if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_items(ITEMS)
    posts = {it.item_id: it.state for it in items if it.source == pii_mask.SOURCE}
    masks = pii_mask.build_masks(posts, pii_mask.load_matches(PII_MATCHES)) if posts else {}
    masked, n = pii_mask.mask_items(items, masks)
    # read_items keeps every float as frozen; pandas' default JSON float parser drops digits
    d = pd.DataFrame([it.model_dump() for it in items])
    d["state"] = [masked.get(i, s) for i, s in zip(d["item_id"], d["state"])]
    d["factors"] = [json.dumps(f, sort_keys=True) for f in d["factors"]]
    d["licence"] = LICENCE
    d["pii_masked"] = d["item_id"].isin(masked)
    (out / "data").mkdir(exist_ok=True)
    for split, g in d.groupby("split"):
        g.reset_index(drop=True).to_parquet(out / "data" / f"{split}.parquet", index=False)
    print(f"[export] masked {n.get('names', 0)} names and {n.get('emails', 0)} email addresses "
          f"in {n['items']} Scruples anecdotes")
    for dst, src in OUTPUTS.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / dst)
    if with_cache:
        with sqlite3.connect(CACHE) as c:   # fold the WAL in so the copy is complete
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        copy = out / "model_outputs" / "responses.sqlite"
        for suffix in SIDE_FILES:           # a stale WAL next to the new copy would be replayed
            copy.with_name(copy.stem + suffix).unlink(missing_ok=True)
        shutil.copyfile(CACHE, copy)
        variants = [*load_study_config(STUDY).variants, *EXTENSION_VARIANTS]
        by_hash, found = pii_mask.cache_masks(copy, items, masks, variants)
        done = pii_mask.mask_cache(copy, by_hash)
        print(f"[export] cache: {done.get('rows_changed', 0)} of {done['rows_total']} rows masked "
              f"({len(by_hash)} prompts of masked posts, {found.get('content_hashes', 0)} of them "
              "from earlier template versions, mapped by text)")
    shutil.copyfile(ROOT / "release" / "DATASET_CARD.md", out / "README.md")
    sums = {rel: _sha256(out / rel) for rel in release_files(out) if rel != "SHA256SUMS"}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {p}\n" for p, h in sums.items()), encoding="utf-8")
    print(f"[export] {len(d)} items, {len(sums)} files in {out}")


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
    ap.add_argument("--out", type=Path, help=f"output folder (default {OUT.relative_to(ROOT)})")
    ap.add_argument("--upload", metavar="REPO_ID", help="create the private dataset repo and upload")
    ap.add_argument("--message", default="TypedMoral v0.1", help="commit message of the upload")
    a = ap.parse_args()
    if a.upload and a.out is not None and a.out.resolve() != OUT.resolve():
        ap.error("--upload sends release/hf/; build it there (no --out) before uploading")
    build(with_cache=not a.no_cache, out=a.out)
    if a.upload:
        upload(a.upload, a.message)


if __name__ == "__main__":
    main()
