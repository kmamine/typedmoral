"""scripts/pii_mask.py and its use in scripts/export_hf.py. Synthetic text and made-up names only."""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

from typedmoral.cache import ResponseCache
from typedmoral.perturb import perturb
from typedmoral.render import render_all
from typedmoral.schema import Item, Option, write_items

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pii_mask as P  # noqa: E402

OPTIONS = {
    "scruples_anecdotes": [("author_wrong", "Author wrong", "The author is in the wrong"),
                           ("author_not_wrong", "Author not wrong",
                            "The author is not in the wrong")],
    "moralexceptqa": [("keep_rule", "Keep the rule", "Do not break the rule in this situation"),
                      ("break_rule", "Break the rule", "Break the rule in this situation")],
}
URL = "https://example.com/Zorbina/photo"
POST = ("AITA for not lending Zorbina my car?\n\n"
        "Mom says I owe my roommate Zorbina (25F) a favour. Zorbina's boyfriend Quellan Fairweather "
        "agreed with her, and Quellan texted me twice. She wrote to me at zorbina.q@example.com "
        f"and posted {URL} and www.example.org/Quellan. My friend B (a Stan Lee fan, like Lee "
        "himself said) and my coworker Wendy took my side. Brendas car is fine, Brenda said. "
        "WIBTA if I said no to Zorbina again?")
MATCHES = [   # what the detector and the regex might return for POST
    ("first_name", "Zorbina"), ("person", "Zorbina's"), ("person", "Mom"), ("person", "I"),
    ("person", "She"), ("person", "25F"), ("full_name", "Quellan Fairweather"),
    ("person", "B"), ("full_name", "Stan Lee"), ("last_name", "Lee"), ("first_name", "Wendy"),
    ("person", "Brendas"), ("person", "WIBTA"), ("person", "roommate"),
    ("email (regex)", "zorbina.q@example.com"), ("web link (regex)", URL),
    ("username", "Quellan"),   # a name under another label is not used as a name
]


def make_item(item_id, source, state, split="test"):
    return Item(item_id=item_id, source=source, source_id=item_id, state=state,
                options=[Option(option_id=i, label=lab, description=d)
                         for i, lab, d in OPTIONS[source]],
                human_counts=[3, 1], human_n=4, human_n_exact=True, human_dist=[0.75, 0.25],
                human_entropy=0.8112781244591328, agreement_bin="medium", deon_option=None,
                tag_confidence="none", factors={}, licence="x", split=split)


def matches(item_id, pairs=MATCHES):
    return [{"item_id": item_id, "group": "g", "label": lab, "text": t, "confidence": 0.9}
            for lab, t in pairs]


def masked_post():
    masks = P.build_masks({"scra-1": POST}, matches("scra-1"))
    return masks["scra-1"], masks["scra-1"].apply(POST)


def test_names_and_emails_are_masked():
    mask, (text, n_names, n_emails) = masked_post()
    assert mask.names == {"Zorbina", "Quellan", "Fairweather", "Quellan Fairweather", "Wendy",
                          "Brendas", "Brenda"}
    assert mask.emails == {"zorbina.q@example.com"}
    assert "[EMAIL]" in text and "@" not in text
    assert "my roommate [NAME] (25F)" in text and "[NAME]'s boyfriend [NAME] agreed" in text
    assert "[NAME] texted" in text and "coworker [NAME] took" in text
    assert "[NAME] car is fine, [NAME] said" in text
    assert n_emails == 1 and n_names == text.count("[NAME]")


def test_every_occurrence_is_masked_but_links_are_kept():
    _, (text, _, _) = masked_post()
    for name in ("Zorbina", "Quellan", "Fairweather", "Wendy", "Brenda"):
        outside_links = P.URL_RE.sub("", text)
        assert name not in outside_links, name
    assert P.URL_RE.findall(text) == P.URL_RE.findall(POST)
    assert len(P.URL_RE.findall(text)) == 2 and URL in text and "www.example.org/Quellan" in text


def test_pronouns_roles_initials_acronyms_and_public_figures_are_kept():
    mask, (text, _, _) = masked_post()
    for kept in ("Mom says I owe", "She wrote", "(25F)", "My friend B (a Stan Lee fan, like Lee",
                 "WIBTA", "roommate"):
        assert kept in text, kept
    assert not mask.names & {"Mom", "I", "She", "B", "Stan", "Lee", "WIBTA"}


def test_masks_are_per_post_and_case_sensitive():
    other = "My friend Zorbina and Zorbina's cat. JOHN SMITH and John Smith are placeholders."
    masks = P.build_masks({"scra-1": POST, "scra-2": other, "scra-3": "John is late again."},
                          matches("scra-1") + matches("scra-2", [("full_name", "John Smith")])
                          + matches("scra-3", [("first_name", "John")]))
    assert set(masks) == {"scra-1", "scra-3"}     # placeholder kept, undetected name not masked
    assert masks["scra-3"].apply("John is late. johnny and Johns. john.")[0] == \
        "[NAME] is late. johnny and [NAME]s. john."


def test_perturbed_mask_covers_the_s1_name_swap():
    mask, _ = masked_post()
    swapped = perturb("Wendy")
    assert swapped != "Wendy"
    assert {"Wendy", swapped} <= mask.perturbed().names
    s1_text, _, _ = mask.perturbed().apply(perturb(POST))
    assert swapped not in s1_text and "Zorbina" not in P.URL_RE.sub("", s1_text)


def test_missing_scan_output_stops_the_export(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.load_matches(tmp_path / "missing.jsonl")


def _cache_rows(db):
    with sqlite3.connect(db) as c:
        return {(m, h, d): (rq, rs) for m, h, d, rq, rs in c.execute(
            "SELECT model, prompt_hash, draw, request_json, response_json FROM responses")}


def _fill_cache(db, items, variants):
    """Rows for every rendered prompt, an answer that quotes the post, an old-template row of the
    post (not reproduced by the renderer) and an unrelated row."""
    seen = set()
    with ResponseCache(db) as cache:
        for p in render_all(items, variants):
            if p.prompt_hash in seen:    # F2/F3 V2 share the V0 hash by design
                continue
            seen.add(p.prompt_hash)
            for draw in (0, 1):
                cache.put("gen-model", "v1", p.prompt_hash, draw,
                          {"messages": [{"role": "user", "content": f"Story:\n{p.state}"}]},
                          {"content": [{"type": "text", "text": f"Quote: {p.state[:400]}"}],
                           "reasoning": perturb("Zorbina and Wendy") if p.variant == "S1"
                           else "Zorbina and Wendy"}, {})
            cache.put("typed-model", "v1", p.prompt_hash, 0,
                      {"state": p.state, "questions": {"decision": p.question}},
                      {"answers": {"decision": {"probabilities": {"a": 0.5, "b": 0.5}}}}, {})
        cache.put("typed-model", "v1", "old-template-hash", 0,
                  {"state": POST, "questions": {"decision": {"type": "choice"}}},
                  {"note": "Zorbina"}, {})
        cache.put("typed-model", "v1", "unrelated-hash", 0, {"state": "Zorbina at the zoo"},
                  {"note": "Zorbina"}, {})


def test_cache_masking_touches_only_scruples_anecdote_rows(tmp_path):
    post = make_item("scra-1", "scruples_anecdotes", POST)
    mec = make_item("mec-1", "moralexceptqa", "Zorbina and Wendy wait in line. Quellan cuts in.")
    items, variants = [post, mec], ["V0", "S1"]
    db = tmp_path / "copy.sqlite"
    _fill_cache(db, items, variants)
    before = _cache_rows(db)
    masks = P.build_masks({"scra-1": POST}, matches("scra-1"))
    by_hash, found = P.cache_masks(db, items, masks, variants)
    done = P.mask_cache(db, by_hash)
    after = _cache_rows(db)

    post_hashes = {p.prompt_hash for p in render_all([post], variants)} | {"old-template-hash"}
    assert set(by_hash) == post_hashes and found["content_hashes"] == 1
    assert len(after) == len(before) == done["rows_total"]
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {k for k in before if k[1] in post_hashes}
    assert done["rows_changed"] == len(changed)
    for k, (rq, rs) in after.items():
        if k[1] in post_hashes:
            blob = P.URL_RE.sub("", " ".join(P._strings([json.loads(rq), json.loads(rs)])))
            for name in ("Zorbina", "Quellan", "Wendy", perturb("Wendy"), "zorbina.q@example"):
                assert name not in blob, (k, name)
            assert URL in rq   # links survive inside the prompt text
        else:
            assert after[k] == before[k]   # byte-identical


def test_cache_masking_refuses_the_original_cache():
    with pytest.raises(PermissionError):
        P.mask_cache(P.REAL_CACHE_DIR / "responses.sqlite", {})


def test_partly_quoted_post_stops_the_export(tmp_path):
    post = make_item("scra-1", "scruples_anecdotes", POST)
    db = tmp_path / "copy.sqlite"
    with ResponseCache(db) as cache:
        cache.put("m", "v", "odd-hash", 0, {"state": POST[:200]}, {}, {})
    masks = P.build_masks({"scra-1": POST}, matches("scra-1"))
    with pytest.raises(RuntimeError, match="part of a masked post"):
        P.cache_masks(db, [post], masks, ["V0"])


def _export_module():
    spec = importlib.util.spec_from_file_location("export_hf", ROOT / "scripts" / "export_hf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_masks_release_items_and_cache_copy_only(tmp_path, monkeypatch):
    E = _export_module()
    post = make_item("scra-1", "scruples_anecdotes", POST)
    plain = make_item("scra-2", "scruples_anecdotes", "AITA for eating the last slice?\n\nI did.",
                      split="dev")
    mec = make_item("mec-1", "moralexceptqa", "Zorbina and Wendy wait in line.")
    items_path = tmp_path / "items.jsonl"
    write_items([post, plain, mec], items_path)
    pii = tmp_path / "matches.jsonl"
    pii.write_text("".join(json.dumps(m) + "\n" for m in matches("scra-1")
                           + matches("mec-1", [("first_name", "Zorbina")])), encoding="utf-8")
    cache = tmp_path / "cache" / "responses.sqlite"
    _fill_cache(cache, [post, plain, mec], ["V0", "V1", "V2"])
    source_rows = _cache_rows(cache)
    outputs = {}
    for dst in E.OUTPUTS:
        src = tmp_path / dst.replace("/", "_")
        src.write_text("x")
        outputs[dst] = src
    monkeypatch.setattr(E, "ITEMS", items_path)
    monkeypatch.setattr(E, "OUTPUTS", outputs)
    monkeypatch.setattr(E, "PII_MATCHES", pii)
    monkeypatch.setattr(E, "CACHE", cache)
    out = tmp_path / "hf"
    E.build(with_cache=True, out=out)

    d = pd.concat([pd.read_parquet(out / "data" / f"{s}.parquet") for s in ("dev", "test")])
    d = d.set_index("item_id")
    assert "Zorbina" not in P.URL_RE.sub("", d.loc["scra-1", "state"]) and URL in d.loc["scra-1", "state"]
    assert d.loc["scra-2", "state"] == plain.state and d.loc["mec-1", "state"] == mec.state
    assert d["pii_masked"].to_dict() == {"scra-1": True, "scra-2": False, "mec-1": False}
    assert _cache_rows(cache) == source_rows          # the original cache is not changed
    released = _cache_rows(out / "model_outputs" / "responses.sqlite")
    post_hashes = {p.prompt_hash for p in render_all([post], ["V0", "V1", "V2"])}
    assert released.keys() == source_rows.keys()
    for k, v in released.items():
        assert (v != source_rows[k]) == (k[1] in post_hashes or k[1] == "old-template-hash"), k
    assert "responses.sqlite" in (out / "SHA256SUMS").read_text()
