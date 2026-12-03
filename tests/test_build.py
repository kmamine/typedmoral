import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from typedmoral.build import assign_splits, stratified_sample
from typedmoral.human import make_human_fields
from typedmoral.schema import Item, Option
from typedmoral.truncate import truncate_state

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from tag_agreement import apply_disagreements, cohen_kappa  # noqa: E402

OPTS = [Option(option_id="a", label="A", description="a"),
        Option(option_id="b", label="B", description="b")]


def mk(i, source="moca", p=0.9, state="s"):
    return Item(
        item_id=f"{source}-{i}", source=source, source_id=str(i), state=state, options=OPTS,
        **make_human_fields([round(p * 100), round((1 - p) * 100)]), human_n_exact=True,
        deon_option="a", tag_confidence="clear", factors={}, licence="x")


def pool():
    items = []
    for src in ("moca", "mec"):
        for b, p in (("high", 0.9), ("medium", 0.7), ("low", 0.5)):
            for i in range(37):
                items.append(mk(f"{b}{i}", "moralexceptqa" if src == "mec" else "moca", p))
    return items


class FakeTok:
    """One token per character (so non-ASCII cuts are plain), plus a byte-level mode."""
    def __init__(self, byte_level=False):
        self.byte_level = byte_level

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8")) if self.byte_level else [ord(c) for c in text]

    def decode(self, ids):
        if self.byte_level:
            return bytes(ids).decode("utf-8", errors="replace")
        return "".join(chr(i) for i in ids)


def test_split_is_deterministic_and_10pct():
    items = pool()
    a = {i.item_id: i.split for i in assign_splits(items, dev_frac=0.10, seed=1)}
    b = {i.item_id: i.split for i in assign_splits(list(reversed(items)), dev_frac=0.10, seed=1)}
    assert a == b
    strata = defaultdict(list)
    for it in items:
        strata[(it.source, it.agreement_bin)].append(a[it.item_id])
    for key, splits in strata.items():
        assert abs(splits.count("dev") - 0.10 * len(splits)) <= 1, key
        assert set(splits) <= {"dev", "test"}


def test_truncate_never_cuts_title_and_sets_flag():
    title = "My title here"
    item = mk(1, state=f"{title}\n\n" + "x" * 500)
    out = truncate_state(item, FakeTok(), 100)
    assert out.truncated is True
    assert out.state.startswith(title + "\n\n")
    assert len(FakeTok().encode(out.state)) <= 100
    assert out.state.count("x") > 0
    short = mk(2, state=f"{title}\n\nbody")
    same = truncate_state(short, FakeTok(), 100)
    assert same.truncated is False and same.state == short.state


def test_truncate_keeps_title_when_title_exceeds_budget():
    item = mk(1, state="t" * 50 + "\n\nbody")
    out = truncate_state(item, FakeTok(), 10)
    assert out.truncated and out.state.startswith("t" * 50)


def test_truncate_handles_non_ascii():
    body = "漢字🙂" * 100
    for tok in (FakeTok(), FakeTok(byte_level=True)):
        out = truncate_state(mk(1, state=f"Titre é\n\n{body}"), tok, 101)
        assert out.truncated and "\ufffd" not in out.state
        assert out.state.startswith("Titre é\n\n")


def test_sample_stratified_by_agreement_bin():
    items = [mk(f"h{i}", p=0.9) for i in range(300)] + [mk(f"m{i}", p=0.7) for i in range(300)] \
        + [mk(f"l{i}", p=0.5) for i in range(10)]
    out = stratified_sample(items, 100, by="agreement_bin", seed=5)
    assert len(out) == 100 and len({i.item_id for i in out}) == 100
    c = Counter(i.agreement_bin for i in out)
    assert c["low"] == 10 and c["high"] == 45 and c["medium"] == 45
    assert [i.item_id for i in out] == [i.item_id for i in
                                        stratified_sample(items, 100, by="agreement_bin", seed=5)]
    assert len(stratified_sample(items[:5], 100)) == 5


def test_cohen_kappa():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0


def test_apply_disagreements_marks_ambiguous():
    items = [mk(1), mk(2)]
    sheet = [{"item_id": items[0].item_id, "tagger_a": "a", "tagger_b": "a"},
             {"item_id": items[1].item_id, "tagger_a": "a", "tagger_b": "b"}]
    out = apply_disagreements(items, sheet)
    assert out[0].tag_confidence == "clear" and out[1].tag_confidence == "ambiguous"
