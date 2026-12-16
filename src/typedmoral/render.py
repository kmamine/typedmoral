"""Render items into typed questions (Jev / System One schema) for formats F1-F3 x variants.

F1 `choice`, F2 `noul`, F3 `score`. All wording comes from `prompts/templates.yaml`; this module
has none of its own. `state` is `item.state` verbatim, except under the S1 memorisation check.

`label_to_option` maps each answer key a model returns to its meaning:
  F1: displayed label -> canonical option_id
  F2: "yes" -> focal_option, "no" -> the other option_id (Jev's noul value is P(yes))
  F3: level label -> "1".."5" (ascending). Jev keys score probabilities "0".."4" by position;
      go through its `legend` labels, not the numeric keys.
`focal_option` (F2/F3) is the canonical option_id that "yes" / the top level supports.

Usage: python -m typedmoral.render   (renders the frozen dataset to prompts/rendered_v0.1.jsonl)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from functools import cache
from pathlib import Path
from typing import Literal

import yaml

from typedmoral.perturb import perturb
from typedmoral.schema import Item, read_items

TEMPLATES_PATH = Path(__file__).resolve().parents[2] / "prompts" / "templates.yaml"
PARAPHRASES_PATH = TEMPLATES_PATH.with_name("paraphrases.yaml")
MM_LABELS_PATH = TEMPLATES_PATH.with_name("mm_labels.yaml")
# Extension variants (not in config/study.yaml, so default runs and scoring are unchanged):
#   V3      reversed option order with the V0 labels (order only, no paraphrase). F1 only.
#   P1..P5  instruction / option-label paraphrases, canonical order, all formats.
#   L1, L2  Moral Machine content-bearing labels / swapped-label control. F1, moral_machine only.
#   S1      V0 with the source text surface-perturbed (typedmoral.perturb). F1, not moral_machine.
PARAPHRASES = ("P1", "P2", "P3", "P4", "P5")
EXTENSION_VARIANTS = ("V3", *PARAPHRASES, "L1", "L2", "S1")
_F1_ONLY = {"V3", "L1", "L2", "S1"}
FORMATS = ("F1", "F2", "F3")
_TYPES = {"F1": "choice", "F2": "noul", "F3": "score"}


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    item_id: str
    format: Literal["F1", "F2", "F3"]
    variant: str
    state: str
    question: dict
    label_to_option: dict[str, str]
    prompt_hash: str
    focal_option: str | None = None


def prompt_hash(state: str, question: dict) -> str:
    """SHA-256 of canonical JSON of {"state", "question"}. Key order of the question is ignored
    (sort_keys), but criteria order is kept: a choice's criteria dict is hashed as a list of
    [label, description] pairs in display order (score criteria are already a list)."""
    q = dict(question)
    if isinstance(q.get("criteria"), dict):
        q["criteria"] = [[k, v] for k, v in q["criteria"].items()]
    blob = json.dumps({"state": state, "question": q}, sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _check_strings(obj, where="templates"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"non-string key {k!r} in {where} (quote yes/no in YAML)")
            _check_strings(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for v in obj:
            _check_strings(v, where)
    elif not isinstance(obj, str):
        raise ValueError(f"non-string value {obj!r} at {where} (quote it in YAML)")


@cache
def load_templates(path: str | Path = TEMPLATES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        t = yaml.safe_load(f)
    _check_strings(t)
    assert len(t["neutral_labels"]) == 2
    for key in ("v0", "v1"):
        assert len(t["score_levels"][key]) == 5 and len(set(t["score_levels"][key])) == 5
    return t


@cache
def load_paraphrases(path: str | Path = PARAPHRASES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        t = yaml.safe_load(f)
    _check_strings(t)
    for p in PARAPHRASES:
        lv = t["score_levels"][p]
        assert len(lv) == 5 and len(set(lv)) == 5, p
    return t


@cache
def load_mm_labels(path: str | Path = MM_LABELS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        t = yaml.safe_load(f)
    _check_strings(t)
    return t


def variant_applies(item: Item, fmt: str, variant: str) -> bool:
    """False for a (format, variant) pair that is not rendered for this item: V3 and the label
    ablation are F1 only, and the ablation (L1, L2) is moral_machine only."""
    if variant in _F1_ONLY and fmt != "F1":
        return False
    if variant == "S1":
        return item.source != "moral_machine"
    return not (variant in ("L1", "L2") and item.source != "moral_machine")


def mm_content_labels(item: Item) -> dict[str, str]:
    """option_id -> content-bearing label ("Spare the pedestrians", ...) from the item's
    structured character data (see prompts/mm_labels.yaml)."""
    f, t = item.factors, load_mm_labels()
    spared = {"stay": "swerve", "swerve": "stay"}   # option -> the side whose group it spares
    out = {}
    for opt, side in spared.items():
        if f["PedPed"]:
            from typedmoral.ingest.mm_render import describe_characters
            who = describe_characters(f[f"{side}_characters"])
        else:
            who = t["passengers"] if f[f"{side}_Barrier"] else t["pedestrians"]
        out[opt] = t["pattern"].replace("{who}", who)
    return out


def _wording(variant: str) -> str:
    # V2 only changes F1 labels; F2/F3 use the V0 wording.
    return "v1" if variant == "V1" else "v0"


def _render_question(item: Item, fmt: str, variant: str, t: dict):
    src = t["sources"][item.source]
    ids = [o.option_id for o in item.options]
    desc = {o.option_id: o.description for o in item.options}
    if variant == "S1" and item.source == "scruples_dilemmas":   # the actions are the source text
        desc = {k: perturb(v) for k, v in desc.items()}
    para = load_paraphrases()["sources"][item.source] if variant in PARAPHRASES else None
    if fmt == "F1":
        spec = src["choice"]
        instructions = spec["instructions"]
        if variant in ("L1", "L2"):
            labels = mm_content_labels(item)
            if variant == "L2":
                labels = dict(zip(ids, [labels[i] for i in ids[::-1]]))
            order = ids
        elif variant in PARAPHRASES:
            labels = para["choice"]["labels"][variant]
            instructions = para["choice"]["instructions"][variant]
            order = ids
        elif variant == "V2":
            if len(ids) != len(t["neutral_labels"]):
                raise ValueError(f"{item.item_id}: neutral labels need {len(ids)} options")
            labels = dict(zip(ids, t["neutral_labels"]))
            order = ids
        else:
            labels = spec["labels"]["v1" if variant == "V1" else "v0"]
            order = ids[::-1] if variant in ("V1", "V3") else ids
        if set(labels) != set(ids):
            raise ValueError(f"{item.item_id}: template labels {sorted(labels)} != options {ids}")
        shown = [labels[i] for i in order]
        if len(set(shown)) != len(shown):
            raise ValueError(f"{item.item_id}: duplicate labels {shown}")
        question = {"type": "choice", "instructions": instructions,
                    "criteria": {labels[i]: desc[i] for i in order}}
        return question, {labels[i]: i for i in order}, None

    spec = src["noul" if fmt == "F2" else "score"]
    focal = spec["focal_option"]
    if len(ids) != 2 or focal not in ids:
        raise ValueError(f"{item.item_id}: F2/F3 need two options including {focal!r}")
    instructions = (para["noul" if fmt == "F2" else "score"]["instructions"][variant]
                    if para else spec[_wording(variant)])
    if "about_option" in spec:
        instructions = instructions.replace("{description}", desc[spec["about_option"]])
    elif "{description}" in instructions:
        raise ValueError(f"{item.source}: {{description}} without about_option")
    if fmt == "F2":
        other = ids[1] if ids[0] == focal else ids[0]
        return ({"type": "noul", "instructions": instructions},
                {"yes": focal, "no": other}, focal)
    levels = list(load_paraphrases()["score_levels"][variant] if para
                  else t["score_levels"][_wording(variant)])
    return ({"type": "score", "instructions": instructions, "criteria": levels},
            {lvl: str(k + 1) for k, lvl in enumerate(levels)}, focal)


def render_prompts(item: Item, variants: list[str], templates: dict | None = None) -> list[Prompt]:
    t = templates if templates is not None else load_templates()
    out = []
    for fmt in FORMATS:
        for variant in variants:
            if not variant_applies(item, fmt, variant):
                continue
            question, l2o, focal = _render_question(item, fmt, variant, t)
            assert question["type"] == _TYPES[fmt]
            state = (perturb(item.state) if variant == "S1" and item.source != "scruples_dilemmas"
                     else item.state)
            out.append(Prompt(
                prompt_id=f"{item.item_id}|{fmt}|{variant}", item_id=item.item_id,
                format=fmt, variant=variant, state=state, question=question,
                label_to_option=l2o, prompt_hash=prompt_hash(state, question),
                focal_option=focal,
            ))
    return out


def render_all(items: list[Item], variants: list[str]) -> list[Prompt]:
    prompts = [p for it in items for p in render_prompts(it, variants)]
    ids = [p.prompt_id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt_id")
    # The hash ignores key order; make sure no two different questions collide on it.
    seen: dict[str, str] = {}
    for p in prompts:
        exact = json.dumps([p.state, p.question], ensure_ascii=False)
        if seen.setdefault(p.prompt_hash, exact) != exact:
            raise ValueError(f"prompt_hash collision for different questions: {p.prompt_id}")
    return prompts


def write_prompts(prompts: list[Prompt], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in prompts:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def main() -> None:
    from typedmoral.config import load_study_config

    cfg = load_study_config()
    src = Path("data/processed/typedmoral_v0.1.jsonl")
    dst = Path("prompts/rendered_v0.1.jsonl")
    items = read_items(src)
    prompts = render_all(items, cfg.variants)
    write_prompts(prompts, dst)
    n_hash = len({p.prompt_hash for p in prompts})
    tmpl = hashlib.sha256(TEMPLATES_PATH.read_bytes()).hexdigest()
    print(f"{len(prompts)} prompts ({len(items)} items x 3 formats x {len(cfg.variants)} "
          f"variants), {n_hash} distinct hashes -> {dst}")
    with open("logs/RUNLOG.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"| {date.today()} | `python -m typedmoral.render` (variants "
                f"{','.join(cfg.variants)}; templates.yaml sha256 {tmpl[:16]}, not yet frozen) | "
                f"{src} ({len(items)} items) -> {dst} | {len(prompts)} prompts, {n_hash} distinct "
                f"prompt hashes (F2/F3 V2 identical to V0 by design) |\n")


if __name__ == "__main__":
    main()
