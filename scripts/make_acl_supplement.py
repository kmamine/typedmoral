"""Build the two anonymised supplementary archives for the ACL 2027 (ARR) submission.

    PYTHONPATH=src:. python scripts/make_acl_supplement.py [--out release/acl2027]

typedmoral_code.zip: the tracked code, configs, prompt templates and tests, with README_CODE.md.
typedmoral_data.zip: the item file (names and emails in the Scruples anecdotes masked, release licence),
the rendered prompts (same masking), every per-item model output, the analysis tables and the
re-analysis results, with README_DATA.md, the datasheet and the licences.

Left out: the raw response cache and the downloaded sources (public; see README_DATA.md), the per-country
Moral Machine counts (the release terms exclude country codes), internal notes, logs, the paper sources,
and the supplement builders, which name the identity strings they remove. Text files are scrubbed with
make_supplement.SCRUB plus the rules below, then every member is scanned with make_supplement.DENY and
SECRET; any hit aborts the build. Same inputs give the same archives (fixed timestamps, sorted members).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import make_supplement as MS  # noqa: E402
import pii_mask  # noqa: E402
from typedmoral.schema import read_items  # noqa: E402

OUT = ROOT / "release" / "acl2027"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
LICENCE = "CC BY-NC-SA 4.0"

CODE_DIRS = ("src/", "analysis/", "scripts/", "tests/", "config/")
CODE_FILES = {"pyproject.toml", "uv.lock", ".python-version", "prompts/templates.yaml", "prompts/paraphrases.yaml",
              "prompts/mm_labels.yaml"}
CODE_DROP = {"scripts/make_supplement.py", "scripts/make_acl_supplement.py", "tests/test_make_supplement.py",
             "scripts/export_hf.py"}
DATA_FILES = ["outputs/scores/item_scores.parquet", "outputs/scores/coverage.json",
              "outputs/scores/dev/item_scores.parquet", "outputs/scores/dev/coverage.json",
              "outputs/scores/ext/test/item_scores.parquet", "outputs/scores/ext/test/coverage.json",
              "outputs/scores/checks/item_scores.parquet", "outputs/scores/checks/coverage.json",
              "outputs/positive_control/preds.jsonl", "data/DATASHEET.md", "data/LICENCES.md"]
DATA_GLOBS = ["paper/tables/*.csv", "reports/acl_revision/gen/*.csv", "reports/acl_revision/gen/*.json",
              "reports/descriptive_report/gen/*.csv", "reports/descriptive_report/gen/*.tex"]
DATA_DROP = re.compile(r"reports/acl_revision/gen/log_|reports/descriptive_report/gen/(app_|paper/)")
# no money cost or GPU hardware in the submission material (the code itself is left as it is)
EXTRA_SCRUB = [(re.compile(r" ?The OpenRouter models cost USD [\d.]+ in total\."), ""),
               (re.compile(r"local GPU \(4 GB\)"), "local"), (re.compile(r"vLLM \(H100\)"), "vLLM"),
               (re.compile(r"/calcul/models/huggingface"), "$HOME/.cache/huggingface"),
               (re.compile(r"# Not part of the frozen study variants \(V0, V1, V2\); this is a post-hoc robustness check\n"
                           r"# approved by the owner after the test-split analysis, not a registered one\."),
                "# Not one of the three main wordings (V0, V1, V2); an additional robustness check, run after\n"
                "# the main analysis.")]
COST_TABLES = {"reports/descriptive_report/gen/tab_answers.tex": [0, 1],
               "reports/descriptive_report/gen/tab_hosted_axes.tex": [0, 1, 2]}


def scrub(text: str) -> str:
    for pat, rep in [*MS.SCRUB, *EXTRA_SCRUB]:
        text = pat.sub(rep, text)
    return text


def keep_columns(text: str, keep: list[int]) -> str:
    """Keep only some columns of a generated LaTeX table (rows with the full number of cells)."""
    m = re.search(r"\\begin\{(tabular|longtable)\}\{([^}]*)\}", text)
    env, spec = m.group(1), m.group(2)
    cols = re.findall(r"[lrc]", spec)
    text = text.replace(f"\\begin{{{env}}}{{{spec}}}", f"\\begin{{{env}}}{{{''.join(cols[i] for i in keep)}}}")
    out = []
    for ln in text.split("\n"):
        if ln.rstrip().endswith("\\\\") and "&" in ln:
            cells = [c.strip() for c in ln.rstrip()[:-2].split("&")]
            if len(cells) == len(cols):
                ln = " & ".join(cells[i] for i in keep) + " \\\\"
        out.append(ln)
    text = "\n".join(out)
    text = text.replace(" and the cost reported by OpenRouter for the models queried there. Mammoth-27B was queried "
                        "through its own endpoint (first deployment shown).", ". Mammoth-27B: first deployment shown.")
    return re.sub(r" and with the measured cost per answer on OpenRouter \([^)]*\)", "", text)


def masked_items() -> tuple[bytes, dict]:
    items = read_items(ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl")
    posts = {it.item_id: it.state for it in items if it.source == pii_mask.SOURCE}
    masks = pii_mask.build_masks(posts, pii_mask.load_matches(pii_mask.MATCHES))
    masked, counts = pii_mask.mask_items(items, masks)
    lines = []
    for it in items:
        d = it.model_dump()
        d["state"] = masked.get(it.item_id, d["state"])
        d["licence"] = LICENCE
        lines.append(json.dumps(d, ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8"), dict(masks=masks, counts=counts)


def masked_prompts(masks: dict) -> bytes:
    from collections import Counter
    out, n = [], Counter()
    for ln in (ROOT / "prompts" / "rendered_v0.1.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        p = json.loads(ln)
        m = masks.get(p["item_id"])
        if m is not None:
            p = pii_mask.mask_json(p, m, n)
        out.append(json.dumps(p, ensure_ascii=False))
    return ("\n".join(out) + "\n").encode("utf-8")


def write_zip(path: Path, prefix: str, members: dict[str, bytes]) -> dict:
    issues = [h for name, data in members.items() for h in MS.problems(name, data)]
    if issues:
        raise SystemExit("anonymity check failed:\n  " + "\n  ".join(issues[:50]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(prefix + name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, members[name])
    return dict(file=str(path.relative_to(ROOT)), members=len(members), mb=round(path.stat().st_size / 2**20, 1))


def code_members() -> dict[str, bytes]:
    import subprocess
    # tracked files plus untracked ones that git does not ignore (the paper scripts written for this submission)
    out = subprocess.run(["git", "ls-files", "-z", "-c", "-o", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    paths = sorted({p for p in out.decode().split("\0") if p})
    files = [p for p in paths if (p in CODE_FILES or p.startswith(CODE_DIRS)) and p not in CODE_DROP
             and (ROOT / p).is_file()]
    members = {}
    for rel in sorted(files):
        data = (ROOT / rel).read_bytes()
        if Path(rel).suffix.lower() in MS.TEXT:
            data = scrub(data.decode("utf-8")).encode("utf-8")
        members[rel] = data
    members["README_CODE.md"] = (ROOT / "release" / "acl2027" / "README_CODE.md").read_bytes()
    return members


def data_members() -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    items, info = masked_items()
    members["data/processed/typedmoral_v0.1.jsonl"] = items
    members["prompts/rendered_v0.1.jsonl"] = masked_prompts(info["masks"])
    rels = list(DATA_FILES)
    for g in DATA_GLOBS:
        rels += [p.relative_to(ROOT).as_posix() for p in sorted(ROOT.glob(g))]
    for rel in rels:
        if DATA_DROP.search(rel):
            continue
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"missing: {rel}")
        data = src.read_bytes()
        if Path(rel).suffix.lower() in MS.TEXT:
            text = scrub(data.decode("utf-8"))
            if rel in COST_TABLES:
                text = keep_columns(text, COST_TABLES[rel])
            data = text.encode("utf-8")
        members[rel] = data
    members["README_DATA.md"] = (ROOT / "release" / "acl2027" / "README_DATA.md").read_bytes()
    sums = "".join(f"{hashlib.sha256(members[k]).hexdigest()}  {k}\n" for k in sorted(members))
    members["data/processed/SHA256SUMS"] = sums.encode()
    print(f"[supplement] masked {info['counts'].get('names', 0)} names and {info['counts'].get('emails', 0)} emails "
          f"in {info['counts'].get('items', 0)} anecdotes", flush=True)
    return members


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    res = [write_zip(a.out / "typedmoral_code.zip", "typedmoral/", code_members()),
           write_zip(a.out / "typedmoral_data.zip", "typedmoral/", data_members())]
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
