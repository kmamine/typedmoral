"""Blind MoCa factor tagging page, the --import merge and scripts/factor_agreement.py.

All writes go to tmp_path; the real sheet and item files are only read.
"""
import csv
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from typedmoral.human import make_human_fields
from typedmoral.ingest.moca import OPTIONS, load_moca
from typedmoral.schema import Item, read_items, write_items

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
needs_frozen = pytest.mark.skipif(not FROZEN.exists(), reason="frozen dataset not present")
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MP = _load("make_tagging_page")
FA = _load("factor_agreement")
TA = _load("tag_agreement")


def mk(i, pf, cr, tag=None):
    question = f"Should person {i} do it?"
    story = f'Story number {i}, with a comma, a quote "x" and <b>markup</b> & more.\nNew line.'
    return Item(
        item_id=f"moca-{i:03d}", source="moca", source_id=f"{i:03d}",
        state=f"{story}\n\n{question}",
        options=OPTIONS, **make_human_fields([10, 15], n=25), human_n_exact=True,
        deon_option="no",
        tag_confidence=tag or FA.derived_tag(pf, cr),
        factors={"question": question, "personal_force": pf, "causal_role": cr,
                 "evitability": ["avoidable"], "beneficiary": [], "locus_of_intervention": []},
        licence="x")


def synthetic():
    return [mk(0, ["personal"], ["instrumental"]), mk(1, ["impersonal"], ["accidental"]),
            mk(2, ["impersonal"], ["instrumental"]), mk(3, ["personal"], ["accidental"]),
            mk(4, [], []), mk(5, ["personal", "impersonal"], ["accidental"])]


def page_data(html):
    found = re.search(r'<script type="application/json" id="story-data">(.*?)</script>', html, re.S)
    return json.loads(found.group(1))


def relabel(items):
    """Same ids and text, every label-derived field flipped."""
    flip = {"personal": "impersonal", "impersonal": "personal",
            "instrumental": "accidental", "accidental": "instrumental"}
    out = []
    for it in items:
        f = dict(it.factors)
        for k in ("personal_force", "causal_role"):
            f[k] = ([flip[v] for v in f.get(k, [])]
                    or ["personal" if k == "personal_force" else "instrumental"])
        out.append(it.model_copy(update={
            "factors": f, "deon_option": "flipped",
            "tag_confidence": "ambiguous" if it.tag_confidence == "clear" else "clear",
            "human_counts": list(reversed(it.human_counts)),
            "human_dist": list(reversed(it.human_dist)), "split": "dev"}))
    return out


def write_answers(path, rows, bom=True):
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\r\n")
        w.writerow(MP.ANSWER_COLUMNS)
        w.writerows(rows)


def check_blind(items):
    html = MP.render_page(items)
    data = page_data(html)
    ids = sorted(it.item_id for it in items if it.source == "moca")
    assert sorted(d["id"] for d in data) == ids
    for i in ids:
        assert i in html
    by_id = {it.item_id: it for it in items}
    for d in data:
        assert set(d) == {"id", "story", "question"}
        assert f"{d['story']}\n\n{d['question']}" == by_id[d["id"]].state
    lowered = html.lower()
    # the page's own text and code (story text removed) name no label field or tag
    shell = re.sub(r'(<script type="application/json" id="story-data">).*?(</script>)', r"\1\2",
                   lowered, flags=re.S)
    for word in ("tag_confidence", "deon_option", "deon", "tagger_a", "expert", "annotat",
                 "is_ambiguous", "human_", "evitab", "beneficiar", "locus", "split", "votes",
                 "ambiguous", "clear", "\u2014"):
        assert word not in shell, word
    assert "<b>markup</b>" not in html                        # story text cannot inject markup
    # nothing derived from labels, votes or splits: flipping all of them gives the same bytes
    assert MP.render_page(relabel(items)) == html
    # offline: no external resources
    for ref in ("http://", "https://", "<link", "src=", "@import", "//cdn"):
        assert ref not in lowered, ref
    assert not re.search(r"\burl\(", lowered)                  # no CSS url(...) loads
    return html, data


def test_synthetic_page_is_blind_complete_and_seeded():
    items = synthetic()
    html, data = check_blind(items)
    assert MP.render_page(items) == html                      # same seed, same page
    assert [d["id"] for d in page_data(MP.render_page(items, seed=1))] != [d["id"] for d in data]


def test_non_moca_items_are_left_out():
    other = mk(9, [], []).model_copy(update={"item_id": "mec-9", "source": "moralexceptqa"})
    data = page_data(MP.render_page(synthetic() + [other]))
    assert "mec-9" not in {d["id"] for d in data} and len(data) == 6


@needs_frozen
def test_real_page_has_all_62_stories_and_no_labels(tmp_path):
    items = read_items(FROZEN)
    html, data = check_blind(items)
    assert len(data) == 62
    assert [d["id"] for d in data] != sorted(d["id"] for d in data)   # shuffled
    out, n = MP.write_page(FROZEN, tmp_path / "p.html")
    assert n == 62 and out.read_text(encoding="utf-8") == html


def test_derived_tag_matches_the_moca_ingest_rule():
    for it in load_moca(ROOT / "tests" / "fixtures" / "moca_sample.json"):
        assert FA.derived_tag(it.factors["personal_force"], it.factors["causal_role"]) == it.tag_confidence


@needs_frozen
def test_derived_tag_reproduces_every_frozen_moca_tag():
    for it in MP.moca_items(read_items(FROZEN)):
        assert FA.derived_tag(it.factors["personal_force"], it.factors["causal_role"]) == it.tag_confidence


def test_import_round_trip(tmp_path):
    items_path, sheet, answers = tmp_path / "items.jsonl", tmp_path / "sheet.csv", tmp_path / "a.csv"
    write_items(synthetic(), items_path)
    note = 'Hard: "pushing", maybe\nsecond line'
    write_answers(answers, [["moca-000", "personal", "instrumental", note],
                            ["moca-001", "impersonal", "cant_tell", ""],
                            ["moca-004", "", "accidental", ""]])
    s = MP.import_answers(answers, sheet, items_path)
    assert s["created"] and s["personal_force"] == 2 and s["causal_role"] == 3 and s["note"] == 1
    with open(sheet, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == MP.SHEET_COLUMNS
        rows = {r["item_id"]: r for r in reader}
    assert len(rows) == 6
    assert rows["moca-000"] == {"item_id": "moca-000", "expert_personal_force": "personal",
                                "expert_causal_role": "instrumental",
                                "tagger_b_personal_force": "personal",
                                "tagger_b_causal_role": "instrumental", "note": note}
    assert rows["moca-005"]["expert_personal_force"] == "personal|impersonal"
    assert rows["moca-004"]["expert_personal_force"] == "" and rows["moca-004"]["tagger_b_causal_role"] == "accidental"
    assert rows["moca-002"]["tagger_b_personal_force"] == ""
    # the sheet reads back through the agreement script's reader
    assert FA.read_factor_sheet(sheet)[0]["tagger_b_causal_role"] == "instrumental"
    # importing the same file again changes nothing and is allowed
    before = sheet.read_bytes()
    MP.import_answers(answers, sheet, items_path)
    assert sheet.read_bytes() == before


def test_import_refuses_unknown_ids_and_writes_nothing(tmp_path):
    items_path, sheet, answers = tmp_path / "items.jsonl", tmp_path / "sheet.csv", tmp_path / "a.csv"
    write_items(synthetic(), items_path)
    write_answers(answers, [["moca-000", "personal", "instrumental", ""],
                            ["moca-999", "personal", "instrumental", ""]])
    with pytest.raises(SystemExit, match="moca-999"):
        MP.import_answers(answers, sheet, items_path)
    assert not sheet.exists()


def test_import_refuses_overwrite_unless_force(tmp_path):
    items_path, sheet = tmp_path / "items.jsonl", tmp_path / "sheet.csv"
    write_items(synthetic(), items_path)
    first, second, blank = tmp_path / "1.csv", tmp_path / "2.csv", tmp_path / "3.csv"
    write_answers(first, [["moca-000", "personal", "instrumental", "n1"]])
    write_answers(second, [["moca-000", "impersonal", "instrumental", "n1"]], bom=False)
    write_answers(blank, [["moca-000", "", "", ""]])
    MP.import_answers(first, sheet, items_path)
    before = sheet.read_bytes()
    with pytest.raises(SystemExit, match="tagger_b_personal_force"):
        MP.import_answers(second, sheet, items_path)
    assert sheet.read_bytes() == before
    MP.import_answers(blank, sheet, items_path)                 # blanks never erase
    assert sheet.read_bytes() == before
    MP.import_answers(second, sheet, items_path, force=True)
    assert FA.read_factor_sheet(sheet)[0]["tagger_b_personal_force"] == "impersonal"


@pytest.mark.parametrize("rows, match", [
    ([["moca-000", "yes", "instrumental", ""]], "personal_force"),
    ([["moca-000", "personal", "not applicable", ""]], "causal_role"),
    ([["moca-000", "personal", "instrumental", ""], ["moca-000", "personal", "accidental", ""]],
     "more than once"),
])
def test_import_refuses_bad_values_and_duplicates(tmp_path, rows, match):
    items_path, sheet, answers = tmp_path / "items.jsonl", tmp_path / "sheet.csv", tmp_path / "a.csv"
    write_items(synthetic(), items_path)
    write_answers(answers, rows)
    with pytest.raises(SystemExit, match=match):
        MP.import_answers(answers, sheet, items_path)
    assert not sheet.exists()


def synthetic_sheet(path):
    # expert pf, expert cr, tagger pf, tagger cr
    spec = {
        "moca-000": ("personal", "instrumental", "personal", "instrumental"),     # agree, clear
        "moca-001": ("impersonal", "accidental", "impersonal", "accidental"),     # agree, ambiguous
        "moca-002": ("impersonal", "instrumental", "impersonal", "accidental"),   # clear -> ambiguous
        "moca-003": ("personal", "accidental", "personal", "cant_tell"),          # clear stays clear
        "moca-004": ("", "", "personal", "accidental"),                           # unannotated
        "moca-005": ("personal|impersonal", "accidental", "impersonal", "instrumental"),  # multi pf
        "moca-006": ("impersonal", "accidental", "personal", "accidental"),       # ambiguous -> clear
        "moca-007": ("personal", "instrumental", "", ""),                         # unanswered
    }
    rows = [{"item_id": k, "expert_personal_force": v[0], "expert_causal_role": v[1],
             "tagger_b_personal_force": v[2], "tagger_b_causal_role": v[3], "note": ""}
            for k, v in spec.items()]
    MP.write_factor_sheet(rows, path)
    return MP.read_factor_sheet(path)


def test_agreement_on_synthetic_sheet(tmp_path):
    rows = synthetic_sheet(tmp_path / "sheet.csv")
    pf = FA.factor_stats(rows, "personal_force")
    assert pf["multi"] == ["moca-005"] and pf["n_expert"] == 6 and pf["n"] == 5
    assert pf["agree"] == 4
    expert = ["personal", "impersonal", "impersonal", "personal", "impersonal"]
    tagged = ["personal", "impersonal", "impersonal", "personal", "personal"]
    assert pf["kappa"] == pytest.approx(TA.cohen_kappa(expert, tagged))
    cr = FA.factor_stats(rows, "causal_role")
    assert cr["n"] == 6 and cr["cant_tell"] == 1 and cr["n_known"] == 5 and cr["agree"] == 3
    assert cr["confusion"][("accidental", "cant_tell")] == 1
    t = FA.tag_stats(rows)
    assert t["n_annotated"] == 7 and t["n"] == 6 and t["agree"] == 4
    assert [r["item_id"] for r in t["changes"]] == ["moca-002", "moca-006"]
    # moca-005: several expert pf levels, rule takes "personal" in any of them -> clear
    assert FA.expert_tag(rows[5]) == "clear" and FA.tagger_tag(rows[5]) == "clear"
    assert [r["item_id"] for r in FA.unannotated(rows)] == ["moca-004"]
    assert FA.tagger_tag(rows[4]) == "clear"
    text = FA.report(rows)
    assert "moca-002" in text and "left out, several expert levels: moca-005" in text
    assert not math.isnan(pf["kappa"])


def test_agreement_script_only_reads(tmp_path, monkeypatch, capsys):
    sheet = tmp_path / "sheet.csv"
    synthetic_sheet(sheet)
    items_path = tmp_path / "items.jsonl"
    write_items(synthetic(), items_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(sys, "argv", ["factor_agreement.py", str(sheet), "--items", str(items_path)])
    FA.main()
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    out = capsys.readouterr().out
    assert "personal_force: stories with one expert level 6" in out
    assert "WARNING moca-007 is not a MoCa item" in out           # not in the synthetic items


@needs_frozen
def test_artifact_page_is_blind_and_has_no_document_skeleton():
    MTP = _load("make_tagging_page")
    items = read_items(FROZEN)
    html = MTP.render_artifact_page(items)
    assert not html.lstrip().lower().startswith(("<!doctype", "<html"))
    assert "<title>MoCa Story Tagging</title>" in html
    ids = {it.item_id for it in MTP.moca_items(items)}
    assert all(i in html for i in ids)
    for leak in ("tagger_a", "deon_option", "tag_confidence", "ambiguous"):
        assert leak not in html
    assert 'db.doc("answers/" + id)' in html
