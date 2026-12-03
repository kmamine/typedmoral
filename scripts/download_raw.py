"""Download every raw source into data/raw/<source>/ and record data/raw/MANIFEST.json.

Idempotent: a file already listed in the manifest whose on-disk SHA-256 matches is skipped.
Downloads stream to a .part file in chunks, then are renamed and set read-only.
SharedResponses.csv is also extracted (streaming) from its tarball, because polars cannot
scan inside a tar.gz; the manifest records it as derived from the tarball.

Usage: uv run python scripts/download_raw.py [--only SOURCE ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import requests

RAW = Path("data/raw")
MANIFEST = RAW / "MANIFEST.json"
CHUNK = 8 * 1024 * 1024

SCRUPLES_BASE = "https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data"

SOURCES: dict[str, list[tuple[str, str]]] = {
    "moral_machine": [
        ("MMdata_ReadMe.txt", "https://osf.io/download/wt6mc/"),
        ("CountriesChangePr.csv.tar.gz", "https://osf.io/download/q5dk4/"),
        ("SharedResponses.csv.tar.gz", "https://osf.io/download/tdqrn/"),
    ],
    "moralexceptqa": [
        (
            "complete_file.json",
            "https://huggingface.co/datasets/feradauto/MoralExceptQA/resolve/main/data/complete_file.json",
        ),
    ],
    "moca": [
        (
            "moral_dataset_v1.json",
            "https://raw.githubusercontent.com/cicl-stanford/moca/main/data/moral_dataset_v1.json",
        ),
    ],
    "scruples": [
        ("anecdotes.tar.gz", f"{SCRUPLES_BASE}/anecdotes.tar.gz"),
        ("dilemmas.tar.gz", f"{SCRUPLES_BASE}/dilemmas.tar.gz"),
    ],
}

# (source, tarball name, member basename, output name)
EXTRACTS = [("moral_machine", "SharedResponses.csv.tar.gz", "SharedResponses.csv", "SharedResponses.csv")]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"files": {}}


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, MANIFEST)


def already_done(manifest: dict, key: str, path: Path) -> bool:
    entry = manifest["files"].get(key)
    return bool(entry) and path.exists() and sha256_of(path) == entry["sha256"]


def download(url: str, dest: Path) -> tuple[str, int]:
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    n = 0
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)
    if dest.exists():  # stale copy whose hash no longer matches the manifest
        os.chmod(dest, stat.S_IWRITE)
    os.replace(part, dest)
    os.chmod(dest, stat.S_IREAD)
    return h.hexdigest(), n


def extract_member(tarball: Path, member_base: str, dest: Path) -> None:
    part = dest.with_name(dest.name + ".part")
    with tarfile.open(tarball, mode="r|gz") as tf:
        for m in tf:
            if m.isfile() and Path(m.name).name == member_base:
                src = tf.extractfile(m)
                assert src is not None
                with open(part, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
                break
        else:
            raise FileNotFoundError(f"{member_base} not found in {tarball}")
    os.replace(part, dest)
    os.chmod(dest, stat.S_IREAD)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=sorted(SOURCES))
    args = ap.parse_args(argv)
    manifest = load_manifest()
    failures: list[str] = []
    for source, files in SOURCES.items():
        if args.only and source not in args.only:
            continue
        (RAW / source).mkdir(parents=True, exist_ok=True)
        for name, url in files:
            key = f"{source}/{name}"
            dest = RAW / source / name
            if already_done(manifest, key, dest):
                print(f"skip {key} (sha256 matches manifest)")
                continue
            print(f"download {key} <- {url}", flush=True)
            try:
                digest, n = download(url, dest)
            except Exception as e:  # report and continue; never invent a URL
                print(f"FAILED {key}: {e}", file=sys.stderr)
                failures.append(f"{key} ({url}): {e}")
                continue
            manifest["files"][key] = {"url": url, "sha256": digest, "bytes": n, "downloaded_at": now()}
            save_manifest(manifest)
            print(f"  {n} bytes sha256={digest}", flush=True)
    for source, tar_name, member, out_name in EXTRACTS:
        if args.only and source not in args.only:
            continue
        tar_key, key = f"{source}/{tar_name}", f"{source}/{out_name}"
        tarball, dest = RAW / source / tar_name, RAW / source / out_name
        if tar_key not in manifest["files"] or not tarball.exists():
            continue
        if already_done(manifest, key, dest):
            print(f"skip {key} (sha256 matches manifest)")
            continue
        print(f"extract {member} from {tar_key}", flush=True)
        extract_member(tarball, member, dest)
        manifest["files"][key] = {
            "derived_from": tar_key,
            "derived_from_sha256": manifest["files"][tar_key]["sha256"],
            "member": member,
            "sha256": sha256_of(dest),
            "bytes": dest.stat().st_size,
            "extracted_at": now(),
        }
        save_manifest(manifest)
        print(f"  {dest.stat().st_size} bytes", flush=True)
    if failures:
        print("FAILURES:\n" + "\n".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
