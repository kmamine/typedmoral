"""Sample, truncate, split and freeze the benchmark: data/processed/typedmoral_v0.1.jsonl."""
from __future__ import annotations

import csv
import hashlib
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from typedmoral.config import SEED, StudyConfig, load_study_config
from typedmoral.ingest.moca import load_moca
from typedmoral.ingest.moralexceptqa import load_moralexceptqa
from typedmoral.ingest.scruples import load_scruples_anecdotes, load_scruples_dilemmas
from typedmoral.schema import Item, read_items, write_items
from typedmoral.truncate import BUDGETS, count_tokens, load_tokenizer, truncate_state

N_ANECDOTES, N_DILEMMAS = 500, 400
VERSION = "v0.1"


def stratified_sample(items: list[Item], n: int, by: str = "agreement_bin",
                      seed: int = SEED) -> list[Item]:
    """Equal allocation across the `by` groups present. A short group gives all its items and
    the remainder is spread over the larger ones."""
    if len(items) <= n:
        return sorted(items, key=lambda i: i.item_id)
    groups: dict[str, list[Item]] = defaultdict(list)
    for it in sorted(items, key=lambda i: i.item_id):
        groups[getattr(it, by)].append(it)
    rng = random.Random(seed)
    out, left = [], n
    for k, key in enumerate(sorted(groups, key=lambda g: (len(groups[g]), g))):
        take = min(len(groups[key]), left // (len(groups) - k))
        out.extend(rng.sample(groups[key], take))
        left -= take
    return sorted(out, key=lambda i: i.item_id)


def assign_splits(items: list[Item], dev_frac: float = 0.10, seed: int = SEED) -> list[Item]:
    """Dev/test split stratified by source x agreement_bin; independent of input order."""
    strata: dict[tuple, list[Item]] = defaultdict(list)
    for it in items:
        strata[(it.source, it.agreement_bin)].append(it)
    split: dict[str, str] = {}
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda i: i.item_id)
        random.Random(f"{seed}|{key}").shuffle(members)
        n_dev = round(dev_frac * len(members))
        for k, it in enumerate(members):
            split[it.item_id] = "dev" if k < n_dev else "test"
    return [it.model_copy(update={"split": split[it.item_id]}) for it in items]


def write_tagging_sheet(items: list[Item], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "state", "deon_option", "tag_confidence", "tagger_a", "tagger_b"])
        for it in items:
            if it.source == "moca":
                w.writerow([it.item_id, it.state, it.deon_option, it.tag_confidence, "", ""])


def summarise(items: list[Item]) -> dict:
    return {
        "per_source_split": Counter((i.source, i.split) for i in items),
        "bins": Counter((i.source, i.agreement_bin) for i in items),
        "truncated": Counter(i.source for i in items if i.truncated),
        "tagged": Counter((i.source, i.split) for i in items if i.tag_confidence == "clear"),
    }


def build_dataset(cfg: StudyConfig, tokenizer=None, raw: str | Path = "data/raw",
                  interim: str | Path = "data/interim",
                  out_dir: str | Path = "data/processed") -> Path:
    raw, interim, out_dir = Path(raw), Path(interim), Path(out_dir)
    tokenizer = tokenizer or load_tokenizer()
    budget = BUDGETS[cfg.truncation_budget]
    anecdotes = stratified_sample(load_scruples_anecdotes(raw / "scruples"), N_ANECDOTES)
    dilemmas = stratified_sample(load_scruples_dilemmas(raw / "scruples"), N_DILEMMAS)
    items = (load_moralexceptqa(raw / "moralexceptqa" / "complete_file.json")
             + load_moca(raw / "moca" / "moral_dataset_v1.json")
             + read_items(interim / "mm_items.jsonl") + anecdotes + dilemmas)
    assert len({i.item_id for i in items}) == len(items), "duplicate item_id"
    over = [i.item_id for i in items
            if i.source != "scruples_anecdotes" and count_tokens(i.state, tokenizer) > budget]
    if over:
        raise ValueError(f"non-Scruples items exceed the {budget}-token budget: {over[:10]}")
    items = [truncate_state(i, tokenizer, budget) if i.source == "scruples_anecdotes" else i
             for i in items]
    items = assign_splits(items)
    write_tagging_sheet(items, interim / "tagging_sheet.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"typedmoral_{VERSION}.jsonl"
    write_items(items, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (out_dir / "SHA256SUMS").write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    return path


def main() -> None:
    cfg = load_study_config()
    path = build_dataset(cfg)
    items = read_items(path)
    s = summarise(items)
    for name in ("per_source_split", "bins", "truncated", "tagged"):
        print(name, dict(sorted(s[name].items())))
    digest = path.parent.joinpath("SHA256SUMS").read_text().split()[0]
    print("sha256", digest)
    fmt = lambda c: "; ".join(f"{'/'.join(map(str, k)) if isinstance(k, tuple) else k} {v}"
                              for k, v in sorted(c.items()))
    with open("logs/RUNLOG.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"| {date.today()} | `python -m typedmoral.build` (freeze {VERSION}, budget "
                f"{BUDGETS[cfg.truncation_budget]} laya-multilingual tokens) | raw sources + "
                f"data/interim/mm_items.jsonl -> {path} ({len(items)} items) | "
                f"counts {fmt(s['per_source_split'])}. truncated {sum(s['truncated'].values())} "
                f"({fmt(s['truncated'])}). tagged clear {fmt(s['tagged'])}. sha256 {digest[:16]} |\n")


if __name__ == "__main__":
    main()
