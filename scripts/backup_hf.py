"""Back up everything git leaves out to the PRIVATE Hugging Face dataset, unmasked.

This is a backup, not a release: it uploads the frozen item file, the rendered prompts, the score
tables, the positive-control predictions and the full response cache exactly as they are on disk
(Scruples text unmasked, every model's raw answers included). It refuses to run unless the target
repository exists and is private. The public release is built separately by scripts/export_hf.py
(masked) and must go to a NEW repository, so that this repository's history never becomes public.

The cache is copied with SQLite's backup API (the live file is only read), checked, uploaded and
then deleted.

    python scripts/backup_hf.py [--repo anonymous/TypedMoral] [--dry-run]

To restore on another machine:
    hf download anonymous/TypedMoral --repo-type dataset --local-dir hf_backup --include "backup/*"
then copy hf_backup/backup/<path> back to <path> (the paths mirror the repository).
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "anonymous/TypedMoral"
PREFIX = "backup"
FILES = [   # repository path below backup/ = path in this repository
    "data/processed/typedmoral_v0.1.jsonl",
    "data/processed/SHA256SUMS",
    "prompts/rendered_v0.1.jsonl",
    "outputs/scores/item_scores.parquet",
    "outputs/scores/coverage.json",
    "outputs/scores/dev/item_scores.parquet",
    "outputs/scores/dev/coverage.json",
    "outputs/scores/ext/test/item_scores.parquet",
    "outputs/scores/ext/test/coverage.json",
    "outputs/scores/checks/item_scores.parquet",
    "outputs/scores/checks/coverage.json",
    "outputs/positive_control/preds.jsonl",
]
CACHE = "outputs/cache/responses.sqlite"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_cache(dst: Path) -> int:
    """Consistent copy of the live cache (read-only on the source); returns its row count."""
    src = sqlite3.connect(f"file:{ROOT / CACHE}?mode=ro", uri=True)
    out = sqlite3.connect(dst)
    with out:
        src.backup(out)
    n = out.execute("select count(*) from responses").fetchone()[0]
    assert out.execute("pragma integrity_check").fetchone()[0] == "ok"
    src.close()
    out.close()
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--dry-run", action="store_true", help="check and list, upload nothing")
    a = ap.parse_args(argv)
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    info = api.dataset_info(a.repo)
    if not info.private:
        raise SystemExit(f"{a.repo} is not private: refusing to upload unmasked data")
    missing = [p for p in FILES + [CACHE] if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    sums = {p: sha256(ROOT / p) for p in FILES}
    with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp:
        snap = Path(tmp) / "responses.sqlite"
        rows = snapshot_cache(snap)
        sums[CACHE] = sha256(snap)
        manifest = (f"Unmasked private backup, {date.today().isoformat()}. Cache rows: {rows}.\n"
                    + "".join(f"{v}  {k}\n" for k, v in sorted(sums.items())))
        print(manifest)
        if a.dry_run:
            return 0
        ops = [CommitOperationAdd(f"{PREFIX}/{p}", str(ROOT / p)) for p in FILES]
        ops.append(CommitOperationAdd(f"{PREFIX}/{CACHE}", str(snap)))
        ops.append(CommitOperationAdd(f"{PREFIX}/SHA256SUMS", manifest.encode()))
        api.create_commit(a.repo, repo_type="dataset", operations=ops,
                          commit_message=f"Private backup of outputs and frozen items ({date.today().isoformat()})")
    print(f"[backup] uploaded {len(ops)} files to {a.repo} under {PREFIX}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
