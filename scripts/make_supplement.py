"""Build the anonymised supplementary ZIP for a double-blind submission (TMLR: at most 100 MB,
anonymised, material the authors created).

Contents: the code, configs, prompt templates, frozen item file, rendered prompts, per-item score
tables, positive-control predictions, the full analysis tables and the run log, so that every table
and figure can be regenerated with `analysis/make_all.py --final --no-rescore` and no model calls.
Left out: the raw response cache (2.5 GB, over the limit), downloaded source data (fetched by
`scripts/download_raw.py`), internal notes, the paper sources, and this script with its test, which
name the identity strings they remove. Mammoth-27B per-item outputs are included (owner
decision, 2026-11-18); --without-mammoth leaves them out.

Text files are scrubbed with SCRUB, then every file in the archive is scanned with DENY and SECRET;
any hit aborts the build.

    python scripts/make_supplement.py [--without-mammoth] [--out release/supplement/typedmoral_supplement.zip]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "release" / "supplement" / "typedmoral_supplement.zip"
PREFIX = "typedmoral_supplement/"
LIMIT = 100 * 1024 * 1024
ZIP_TIME = (1980, 1, 1, 0, 0, 0)          # fixed timestamps: same inputs, same archive

# tracked files: directories and single files to ship
KEEP_DIRS = ("src/", "analysis/", "scripts/", "tests/", "config/", "prompts/", "data/", "paper/tables/",
             "paper/figures/")
KEEP_FILES = {"README.md", "specs.md", "pyproject.toml", "uv.lock", ".python-version", "logs/RUNLOG.md",
              "release/README.md", "release/DATASET_CARD.md", "release/REPRODUCE.md"}
DROP_FILES = {"scripts/make_supplement.py", "tests/test_make_supplement.py"}
# untracked outputs the analysis reads (gitignored, so listed by hand)
EXTRA = ("data/processed/typedmoral_v0.1.jsonl", "prompts/rendered_v0.1.jsonl",
         "outputs/scores/item_scores.parquet", "outputs/scores/coverage.json",
         "outputs/scores/dev/item_scores.parquet", "outputs/scores/dev/coverage.json",
         "outputs/scores/ext/test/item_scores.parquet", "outputs/scores/ext/test/coverage.json",
         "outputs/positive_control/preds.jsonl",
         "outputs/scores/checks/item_scores.parquet", "outputs/scores/checks/coverage.json")
MAMMOTH = {"mammoth_27b", "mammoth_27b_q92"}
TEXT = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".json", ".jsonl", ".csv", ".tex", ".sh", ".lock", ".cfg",
        ".ini", ""}

# (pattern, replacement), applied in order to every text file
SCRUB = [
    (re.compile(r"Kerkouri,\s*Mohamed Amine"), "Anonymous"),
    (re.compile(r"Mohamed Amine Kerkouri"), "Anonymous"),
    (re.compile(r"kerkouri(\d{4})"), r"anonymous\1"),
    (re.compile(r"https://github\.com/kmamine/typedmoral(\.git)?"), "<anonymised repository>"),
    (re.compile(r"kmamine"), "anonymous"),
    (re.compile(r"Amine-+CV"), "anonymous"),
    (re.compile(r"C:[\\/]+Users[\\/]+kerko[\\/]+Documents[\\/]+Research[\\/]+sys1bench", re.I), "<repo>"),
]
DENY = re.compile(r"kerko|kmamine|amine-+cv|\bamine\b|f-initiatives|sofia-users|/calcul/|sys1bench", re.I)
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|"
                    r"(?i:(?:api_?key|token|secret)\s*[:=]\s*['\"][A-Za-z0-9_.\-]{16,}['\"])")

README = """# TypedMoral: supplementary material

Anonymised code and data for the submission "Auditing Typed Decision Models Against Human Moral
Vote Distributions". Everything here was created by the authors, except the item text, which is
reformatted from the public releases of Moral Machine, MoralExceptQA, MoCa and Scruples (terms in
`data/LICENCES.md`).

## Contents

- `src/typedmoral/`: benchmark construction, prompt rendering, model adapters, the cached runner,
  scoring and statistics. `analysis/`: `make_all.py` (all analysis tables) and `paper_figures.py`
  (paper figures and tables). `tests/`: the test suite.
- `config/`, `prompts/`: model registry with pinned revisions, study settings, prompt templates,
  paraphrases, and every rendered prompt (`prompts/rendered_v0.1.jsonl`).
- `data/processed/typedmoral_v0.1.jsonl`: the 2,010 frozen items with splits (sha256 in
  `data/processed/SHA256SUMS`). `data/DATASHEET.md`, `data/LICENCES.md`, `release/DATASET_CARD.md`.
- `outputs/scores/`: one row per model, item, format and wording with the model probabilities and
  every per-item metric (test, dev, and the extension wordings). `outputs/positive_control/`.
- `paper/tables/`, `paper/figures/`: the full analysis tables behind the paper, including every
  paired test.
- `specs.md`: the study design as run. `logs/RUNLOG.md`: run log (the run-cost table is read from it).

## Reproducing the tables without model calls

```bash
uv sync
uv run python scripts/download_raw.py          # public sources; the country file is needed by one table
uv run python analysis/make_all.py --final --no-rescore
uv run python analysis/paper_figures.py
uv run pytest -m "not gpu and not slow"
```

`--no-rescore` computes everything from `outputs/scores/`. Re-scoring from raw model responses
needs the response cache (2.5 GB, above the 100 MB supplement limit); it will be released with the
public dataset. `release/REPRODUCE.md` lists the full pipeline, including the model runs.
"""
MAMMOTH_NOTE = """
## Not included

Per-item outputs of Mammoth-27B, a limited-access hosted model, are withheld; its rows are removed
from `outputs/scores/`. `analysis/make_all.py --final --no-rescore` reruns every analysis table
without those rows; the tables as generated with them are in `paper/tables/`.
`analysis/paper_figures.py` needs the Mammoth-27B rows and stops when they are absent.
"""


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def select(paths: list[str]) -> list[str]:
    """Tracked files to ship: KEEP_DIRS and KEEP_FILES, minus DROP_FILES."""
    keep = [p for p in paths if (p in KEEP_FILES or p.startswith(KEEP_DIRS)) and p not in DROP_FILES]
    return sorted(keep)


def scrub(text: str) -> str:
    for pat, rep in SCRUB:
        text = pat.sub(rep, text)
    return text


def problems(name: str, data: bytes) -> list[str]:
    """Identity or secret strings in one archive member. Parquet is read and its text columns
    scanned, since compression hides strings from a byte scan."""
    if name.endswith(".parquet"):
        d = pd.read_parquet(io.BytesIO(data))
        texts = ["\n".join(d[c].dropna().astype(str).unique()) for c in d.columns if d[c].dtype == object]
        text = "\n".join(texts)
    else:
        text = data.decode("utf-8", errors="replace")
    hits = [f"{name}: identity '{m.group(0)}'" for m in DENY.finditer(text)]
    hits += [f"{name}: secret-like '{m.group(0)[:12]}...'" for m in SECRET.finditer(text)]
    return hits


def payload(rel: str, include_mammoth: bool) -> bytes:
    src = ROOT / rel
    if rel.endswith(".parquet") and not include_mammoth:
        d = pd.read_parquet(src)
        buf = io.BytesIO()
        d[~d["config"].isin(MAMMOTH)].reset_index(drop=True).to_parquet(buf, index=False)
        return buf.getvalue()
    if rel.endswith("coverage.json") and not include_mammoth:
        cov = {k: v for k, v in json.loads(src.read_text(encoding="utf-8")).items() if k not in MAMMOTH}
        return (json.dumps(cov, indent=2) + "\n").encode()
    data = src.read_bytes()
    if Path(rel).suffix.lower() in TEXT:
        data = scrub(data.decode("utf-8")).encode("utf-8")
    return data


def build(out: Path = OUT, include_mammoth: bool = True) -> dict:
    files = select(tracked()) + [p for p in EXTRA if (ROOT / p).exists()]
    missing = [p for p in EXTRA if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"missing outputs: {missing}")
    members = {p: payload(p, include_mammoth) for p in files}
    members["SUPPLEMENT_README.md"] = (README + ("" if include_mammoth else MAMMOTH_NOTE)).encode()
    issues = [h for name, data in members.items() for h in problems(name, data)]
    if issues:
        raise SystemExit("anonymity check failed:\n  " + "\n  ".join(issues[:50]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(PREFIX + name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, members[name])
    size = out.stat().st_size
    if size > LIMIT:
        raise SystemExit(f"{out} is {size / 2**20:.1f} MB, above the 100 MB limit")
    return dict(files=len(members), mb=round(size / 2**20, 1), mammoth=include_mammoth, out=str(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--without-mammoth", action="store_true",
                    help="remove Mammoth-27B rows from the score tables")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.out, not a.without_mammoth)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
