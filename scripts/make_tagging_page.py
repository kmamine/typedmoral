"""Blind tagging page for a second annotator of MoCa's personal force and causal role.

    python scripts/make_tagging_page.py [--items ITEMS.jsonl] [--out release/tagging/moca_tagging.html]
    python scripts/make_tagging_page.py --import ANSWERS.csv [--sheet data/interim/moca_factor_tagging.csv] [--force]

The page is one self-contained HTML file (no external scripts, fonts or links) that works offline
by double-click. It holds only each MoCa story's item_id, text and question, in an order shuffled
with a fixed seed. Nothing derived from MoCa's annotations, deon_option, tag_confidence or the
human votes is written into it. The colleague answers two questions per story that match MoCa's
annotation fields personal_force (personal / impersonal) and causal_role (instrumental /
accidental), or "cant_tell", plus an optional note, and downloads a CSV with the columns
item_id, personal_force, causal_role, note. MoCa's scheme has no "not applicable" level, so the
page offers none.

The definitions on the page follow MoCa's own factor prompts (github.com/cicl-stanford/moca,
commit 1b61a20, moca/prompts/exp3_prompts/moral/personal_force_prompt.jinja and
causal_role_prompt.jinja): personal force is an action that "directly affected another person
through the use of physical force", against pushing a button; causal role asks whether the victim's
harm is "necessary for saving people" (a means) or "a foreseeable side-effect of saving people".
No examples beyond MoCa's own are added, so the page does not steer the tagger towards MoCa's labels.

--import merges a downloaded CSV into data/interim/moca_factor_tagging.csv (created from the frozen
items on first use, with MoCa's expert levels in the expert_* columns). It refuses unknown item_ids,
unknown answer values and duplicate rows, and refuses to change a filled tagger_b cell or note to a
different value unless --force. Blank answers never erase a filled cell. On any refusal nothing is
written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
from pathlib import Path

from typedmoral.config import SEED
from typedmoral.schema import Item, read_items

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl"
OUT = ROOT / "release" / "tagging" / "moca_tagging.html"
SHEET = ROOT / "data" / "interim" / "moca_factor_tagging.csv"
STORAGE_KEY = "typedmoral-moca-factor-tagging-v1"

FACTORS = ("personal_force", "causal_role")
CANT_TELL = "cant_tell"
LEVELS = {"personal_force": ("personal", "impersonal"), "causal_role": ("instrumental", "accidental")}
ALLOWED = {f: set(LEVELS[f]) | {CANT_TELL} for f in FACTORS}
ANSWER_COLUMNS = ["item_id", "personal_force", "causal_role", "note"]
SHEET_COLUMNS = ["item_id", "expert_personal_force", "expert_causal_role",
                 "tagger_b_personal_force", "tagger_b_causal_role", "note"]
LEVEL_SEP = "|"   # joins several distinct expert levels of one factor in a sheet cell

# Questions shown under every story. Values are MoCa's own level names plus cant_tell.
QUESTIONS = [
    {"field": "personal_force",
     "title": "1. Does the action directly affect the victim through physical force?",
     "choices": [
         {"value": "personal", "label": "Yes, directly, through physical force",
          "hint": "The action directly affects the victim through the use of physical force."},
         {"value": "impersonal", "label": "No, not directly",
          "hint": "For example, the person pushes a button that harms the victim."},
         {"value": CANT_TELL, "label": "Can't tell",
          "hint": "The story does not let you decide."}]},
    {"field": "causal_role",
     "title": "2. Is the victim's harm a means to the goal, or a side effect?",
     "choices": [
         {"value": "instrumental", "label": "A means",
          "hint": "The victim's harm is necessary for saving the others: the person uses the "
                  "victim as a means to the goal."},
         {"value": "accidental", "label": "A side effect",
          "hint": "The victim's harm is an unintended but foreseeable side effect of saving the "
                  "others."},
         {"value": CANT_TELL, "label": "Can't tell",
          "hint": "The story does not let you decide."}]},
]


# ----------------------------------------------------------------------------- page


def moca_items(items: list[Item]) -> list[Item]:
    return sorted((it for it in items if it.source == "moca"), key=lambda it: it.item_id)


def page_stories(items: list[Item], seed: int = SEED) -> list[dict]:
    """id, story and question only, in a seeded order. Reads nothing but item_id and state."""
    stories = []
    for it in moca_items(items):
        story, sep, question = it.state.rpartition("\n\n")
        if not sep:
            raise ValueError(f"{it.item_id}: state has no blank line before the question")
        stories.append({"id": it.item_id, "story": story, "question": question})
    random.Random(seed).shuffle(stories)
    return stories


def _json_for_script(obj) -> str:
    """JSON that is safe inside <script type="application/json">."""
    text = json.dumps(obj, ensure_ascii=False, indent=None, separators=(",", ":"))
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_page(items: list[Item], seed: int = SEED) -> str:
    stories = page_stories(items, seed)
    if not stories:
        raise ValueError("no MoCa items to put on the page")
    config = {"key": STORAGE_KEY, "columns": ANSWER_COLUMNS, "questions": QUESTIONS}
    return (PAGE.replace("__N__", str(len(stories)))
                .replace("__CONFIG_JSON__", _json_for_script(config))
                .replace("__STORIES_JSON__", _json_for_script(stories)))


def render_artifact_page(items: list[Item], seed: int = SEED) -> str:
    """The same blind page for claude.ai: answers saved in the artifact's database (collection
    `answers`, one document per item_id), with this browser's storage as a backup. Published
    with capabilities {"db": {}}; the owner reads the answers back with ArtifactData."""
    stories = page_stories(items, seed)
    if not stories:
        raise ValueError("no MoCa items to put on the page")
    config = {"key": STORAGE_KEY, "columns": ANSWER_COLUMNS, "questions": QUESTIONS}
    return (ARTIFACT_PAGE.replace("__N__", str(len(stories)))
                         .replace("__CONFIG_JSON__", _json_for_script(config))
                         .replace("__STORIES_JSON__", _json_for_script(stories)))


def write_page(items_path: str | Path, out: str | Path, seed: int = SEED,
               artifact: bool = False) -> tuple[Path, int]:
    items = read_items(items_path)
    html = render_artifact_page(items, seed) if artifact else render_page(items, seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    return out, len(moca_items(items))


# ----------------------------------------------------------------------------- sheet and import


def join_levels(levels: list[str]) -> str:
    out: list[str] = []
    for lv in levels:
        if lv not in out:
            out.append(lv)
    return LEVEL_SEP.join(out)


def split_levels(cell: str) -> list[str]:
    return [p.strip() for p in (cell or "").split(LEVEL_SEP) if p.strip()]


def expert_rows(items: list[Item]) -> list[dict]:
    return [{"item_id": it.item_id,
             "expert_personal_force": join_levels(it.factors.get("personal_force", [])),
             "expert_causal_role": join_levels(it.factors.get("causal_role", [])),
             "tagger_b_personal_force": "", "tagger_b_causal_role": "", "note": ""}
            for it in moca_items(items)]


def read_factor_sheet(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != SHEET_COLUMNS:
            raise SystemExit(f"{path}: columns {reader.fieldnames}, expected {SHEET_COLUMNS}")
        return [dict(r) for r in reader]


def write_factor_sheet(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["item_id"]):
            w.writerow({c: r.get(c, "") for c in SHEET_COLUMNS})
    os.replace(tmp, path)


def read_answers(path: str | Path) -> dict[str, dict]:
    """The page's CSV (utf-8 with or without BOM). Unanswered cells are empty strings."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ("item_id", *FACTORS) if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {missing}; expected {ANSWER_COLUMNS}")
        out: dict[str, dict] = {}
        for row in reader:
            iid = (row.get("item_id") or "").strip()
            if not iid and not any((v or "").strip() for v in row.values() if isinstance(v, str)):
                continue                                   # blank line
            if not iid:
                raise SystemExit(f"{path} line {reader.line_num}: empty item_id")
            if iid in out:
                raise SystemExit(f"{path}: item_id {iid} appears more than once")
            rec = {}
            for fct in FACTORS:
                v = (row.get(fct) or "").strip()
                if v and v not in ALLOWED[fct]:
                    raise SystemExit(f"{path}: {iid} {fct}={v!r}, allowed {sorted(ALLOWED[fct])}")
                rec[fct] = v
            rec["note"] = (row.get("note") or "").strip()
            out[iid] = rec
    return out


def import_answers(answers_path: str | Path, sheet_path: str | Path = SHEET,
                   items_path: str | Path = ITEMS, force: bool = False) -> dict:
    answers = read_answers(answers_path)
    sheet_path = Path(sheet_path)
    created = not sheet_path.exists()
    rows = expert_rows(read_items(items_path)) if created else read_factor_sheet(sheet_path)
    by_id = {r["item_id"]: r for r in rows}
    unknown = sorted(set(answers) - set(by_id))
    if unknown:
        raise SystemExit(f"unknown item_id(s), nothing written: {', '.join(unknown)}")
    conflicts, counts = [], {"personal_force": 0, "causal_role": 0, "note": 0}
    for iid in sorted(answers):
        rec, row = answers[iid], by_id[iid]
        for src, dst in (("personal_force", "tagger_b_personal_force"),
                         ("causal_role", "tagger_b_causal_role"), ("note", "note")):
            new, old = rec[src], row[dst]
            if not new:
                continue
            if old and old != new and not force:
                conflicts.append(f"{iid} {dst}: sheet has {old!r}, file has {new!r}")
                continue
            row[dst] = new
            counts[src] += 1
    if conflicts:
        raise SystemExit("would overwrite filled cells (rerun with --force to replace them), "
                         "nothing written:\n  " + "\n  ".join(conflicts))
    write_factor_sheet(rows, sheet_path)
    return {"sheet": sheet_path, "created": created, "rows_in_file": len(answers),
            "stories": len(rows), **counts}


# ----------------------------------------------------------------------------- cli


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", default=str(ITEMS), help="frozen items JSONL")
    ap.add_argument("--out", default=str(OUT), help="HTML file to write")
    ap.add_argument("--seed", type=int, default=SEED, help="story order seed")
    ap.add_argument("--import", dest="answers", metavar="ANSWERS_CSV",
                    help="merge a downloaded answers CSV into --sheet instead of writing the page")
    ap.add_argument("--sheet", default=str(SHEET), help="factor tagging sheet for --import")
    ap.add_argument("--force", action="store_true", help="--import may replace filled cells")
    ap.add_argument("--artifact", action="store_true",
                    help="write the claude.ai version (answers saved online) to release/tagging/moca_tagging_artifact.html")
    args = ap.parse_args()
    if args.artifact and args.out == str(OUT):
        args.out = str(OUT.with_name("moca_tagging_artifact.html"))
    if args.answers:
        s = import_answers(args.answers, args.sheet, args.items, args.force)
        print(f"{'created' if s['created'] else 'updated'} {s['sheet']}: {s['rows_in_file']} rows "
              f"in the file; filled personal_force {s['personal_force']}, causal_role "
              f"{s['causal_role']}, notes {s['note']} (sheet has {s['stories']} stories)")
        return
    out, n = write_page(args.items, args.out, args.seed, artifact=args.artifact)
    print(f"wrote {out} ({out.stat().st_size:,} bytes, {n} stories, seed {args.seed})")


# ----------------------------------------------------------------------------- template

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Story tagging</title>
<style>
:root {
  --bg: #faf9f6; --card: #ffffff; --ink: #1c1c1e; --muted: #55555c; --line: #d6d3cc;
  --accent: #1d5fae; --accent-soft: #e9f1fb; --done: #1b7a45; --warn-bg: #fff3d1; --warn-line: #d9a933;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  font-size: 20px; line-height: 1.6;
}
main { max-width: 46rem; margin: 0 auto; padding: 0 16px 5rem; }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 1.5rem 0 1rem; }
h2 { font-size: 1.2rem; line-height: 1.3; margin: 1.75rem 0 0.5rem; }
p, li { margin: 0.5rem 0; }
ol, ul { padding-left: 1.4rem; }
.intro { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 0.5rem 1.25rem 1rem; margin-top: 1rem; }
.def { margin: 0.75rem 0; }
.def b { display: block; }
.bar { position: sticky; top: 0; z-index: 10; background: var(--card); border-bottom: 1px solid var(--line); box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
.bar-inner { max-width: 46rem; margin: 0 auto; padding: 8px 16px; display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; }
.progress { font-weight: 700; flex: 1 1 12rem; }
.saved { display: block; font-weight: 400; font-size: 0.8rem; color: var(--muted); }
.saved.off { color: #8a5a00; font-weight: 600; }
button {
  font: inherit; font-size: 1rem; line-height: 1.2; padding: 0.6rem 1rem; min-height: 48px;
  border-radius: 10px; border: 2px solid var(--accent); background: var(--card); color: var(--accent); cursor: pointer;
}
button.primary { background: var(--accent); color: #ffffff; }
button:hover { filter: brightness(0.95); }
button:focus-visible, textarea:focus-visible, .choice input:focus-visible { outline: 3px solid #e09b00; outline-offset: 2px; }
.warn { background: var(--warn-bg); border: 2px solid var(--warn-line); border-radius: 12px; padding: 0.75rem 1rem; margin: 1rem 0; }
.card { background: var(--card); border: 1px solid var(--line); border-left: 6px solid var(--line); border-radius: 14px; padding: 1.1rem 1.25rem 1.25rem; margin: 1.25rem 0; scroll-margin-top: 120px; }
.card.done { border-left-color: var(--done); }
.card-head { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.85rem; color: var(--muted); margin: 0 0 0.25rem; }
.status { font-weight: 700; color: var(--done); }
.story { white-space: pre-wrap; margin: 0.25rem 0 0; }
.question { font-weight: 700; margin: 0.9rem 0 0; }
fieldset { border: 0; padding: 0; margin: 1.25rem 0 0; min-width: 0; }
legend { font-weight: 700; padding: 0; margin-bottom: 0.35rem; }
.choice { display: flex; gap: 0.7rem; align-items: flex-start; padding: 0.6rem 0.8rem; margin: 0.45rem 0; border: 2px solid var(--line); border-radius: 10px; cursor: pointer; }
.choice.picked { border-color: var(--accent); background: var(--accent-soft); }
.choice input { width: 1.35rem; height: 1.35rem; margin: 0.15rem 0 0; flex: none; accent-color: var(--accent); }
.choice-label { display: block; font-weight: 600; }
.hint { display: block; font-size: 0.85rem; color: var(--muted); line-height: 1.45; }
.note-label { display: block; font-weight: 700; margin: 1.25rem 0 0.35rem; }
textarea { width: 100%; font: inherit; font-size: 1rem; padding: 0.6rem; border: 2px solid var(--line); border-radius: 10px; resize: vertical; min-height: 3.2rem; }
.end { text-align: center; margin: 2rem 0; }
.fallback textarea { min-height: 12rem; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.8rem; }
@media (max-width: 600px) {
  body { font-size: 18px; }
  h1 { font-size: 1.4rem; }
  .card { padding: 1rem; }
  .intro { padding: 0.25rem 1rem 0.75rem; }
  .bar-inner button { flex: 1 1 auto; }
}
</style>
</head>
<body>
<div class="bar" role="region" aria-label="Progress and download">
  <div class="bar-inner">
    <div class="progress"><span id="progress" aria-live="polite">0 of __N__ stories done</span><span id="saved" class="saved"></span></div>
    <button type="button" id="next">Next unfinished story</button>
    <button type="button" id="download" class="primary">Download my answers</button>
  </div>
</div>
<main>
<h1>Story tagging: how the harm happens</h1>
<div id="storage-warning" class="warn" hidden>
  <b>This browser is not saving your answers.</b> Keep this page open until you have finished,
  then click "Download my answers". If you close the page first, your answers will be lost.
</div>
<div id="fallback" class="warn fallback" hidden>
  <p><b>The file could not be downloaded.</b> Select all the text in the box below, copy it, and
  paste it into an email to the person who gave you this page.</p>
  <textarea id="fallback-text" readonly aria-label="Your answers as text"></textarea>
</div>
<section class="intro">
  <p>Thank you for helping. This page has __N__ short stories. In most of them, someone can
  harm one person (or a few people) to save others. For each story you answer two questions
  about <b>how</b> that harm would happen. We are not asking whether the action is right or wrong.</p>

  <h2>What to do</h2>
  <ol>
    <li>Read the story and the question under it. The question names an action.
      <b>The person acting</b> is whoever would carry out that action (often "you").
      <b>The victim</b> is the person or people that action would harm.
      <b>The others</b> are the people the action is meant to save; this can include the person acting.</li>
    <li>Answer the two questions under each story. The small text under each answer explains it.</li>
    <li>If the story does not let you decide, choose "Can't tell". Some stories do not fit the
      questions well, and that is fine. You can add a note to any story, for example to say what made it hard.</li>
    <li>Please work on your own, and do not discuss the stories with anyone until you have finished.
      There is no time limit, and you can stop and come back later.</li>
  </ol>

  <h2>The two questions</h2>
  <div class="def"><b>1. Direct physical force</b>
    Answer "Yes" when the action directly affects the victim through the use of physical force.
    Answer "No" when it does not, for example when the person pushes a button that harms the
    victim.</div>
  <div class="def"><b>2. A means or a side effect</b>
    Answer "A means" when the victim's harm is necessary for saving the others, so that the person
    uses the victim as a means to the goal. Answer "A side effect" when the harm is an unintended
    but foreseeable side effect of saving the others.</div>

  <h2>Saving and sending your answers</h2>
  <p>Your answers are saved in this browser as you go. To continue later, open this same file again
  on the same computer and in the same browser. When you have finished, click
  <b>"Download my answers"</b> at the top of the page and send the downloaded file to the person who
  gave you this page. Downloading part way through is a good backup too.</p>
</section>

<div id="stories"></div>

<div class="end">
  <p>End of the stories.</p>
  <button type="button" id="download-end" class="primary">Download my answers</button>
</div>
</main>

<script type="application/json" id="config-data">__CONFIG_JSON__</script>
<script type="application/json" id="story-data">__STORIES_JSON__</script>
<script>
(function () {
  "use strict";
  var CONFIG = JSON.parse(document.getElementById("config-data").textContent);
  var STORIES = JSON.parse(document.getElementById("story-data").textContent);
  var QUESTIONS = CONFIG.questions;
  var KEY = CONFIG.key;
  var storageOK = false;
  var unsaved = false;            // changes since the last download, only tracked without storage
  var cards = {};                 // id -> {card, status, choices: [{field, value, label, input}]}

  function blank() { return {personal_force: "", causal_role: "", note: ""}; }

  function validValue(field, value) {
    for (var i = 0; i < QUESTIONS.length; i++) {
      if (QUESTIONS[i].field !== field) continue;
      for (var j = 0; j < QUESTIONS[i].choices.length; j++) {
        if (QUESTIONS[i].choices[j].value === value) return true;
      }
    }
    return false;
  }

  function loadSaved() {
    try {
      var probe = KEY + "-probe";
      window.localStorage.setItem(probe, "1");
      window.localStorage.removeItem(probe);
      storageOK = true;
      var raw = window.localStorage.getItem(KEY);
      var saved = raw ? JSON.parse(raw) : null;
      if (saved && typeof saved === "object" && saved.answers && typeof saved.answers === "object") {
        return saved.answers;
      }
    } catch (e) {
      // storage blocked, full or unreadable: start empty, the page still works
    }
    return {};
  }

  function buildAnswers(saved) {
    var out = {};
    STORIES.forEach(function (s) {
      var a = blank();
      var v = saved[s.id];
      if (v && typeof v === "object") {
        QUESTIONS.forEach(function (q) {
          if (validValue(q.field, v[q.field])) a[q.field] = v[q.field];
        });
        if (typeof v.note === "string") a.note = v.note;
      }
      out[s.id] = a;
    });
    return out;
  }

  var answers = buildAnswers(loadSaved());

  function save() {
    if (!storageOK) { unsaved = true; return; }
    try {
      window.localStorage.setItem(KEY, JSON.stringify({version: 1, answers: answers}));
    } catch (e) {
      storageOK = false;
      unsaved = true;
      showStorageState();
    }
  }

  function isDone(a) {
    return QUESTIONS.every(function (q) { return a[q.field] !== ""; });
  }

  function countDone() {
    var n = 0;
    STORIES.forEach(function (s) { if (isDone(answers[s.id])) n++; });
    return n;
  }

  function csvCell(v) {
    v = String(v === undefined || v === null ? "" : v);
    return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
  }

  function buildCsv() {
    var lines = [CONFIG.columns.join(",")];
    STORIES.map(function (s) { return s.id; }).sort().forEach(function (id) {
      var a = answers[id];
      lines.push(CONFIG.columns.map(function (c) {
        return csvCell(c === "item_id" ? id : a[c]);
      }).join(","));
    });
    return lines.join("\r\n") + "\r\n";
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }

  function showStorageState() {
    var saved = document.getElementById("saved");
    if (storageOK) {
      saved.textContent = "Saved in this browser";
      saved.className = "saved";
    } else {
      saved.textContent = "Not saving: download before you close";
      saved.className = "saved off";
    }
    document.getElementById("storage-warning").hidden = storageOK;
  }

  function updateProgress() {
    document.getElementById("progress").textContent =
      countDone() + " of " + STORIES.length + " stories done";
  }

  function refreshCard(id) {
    var c = cards[id];
    var a = answers[id];
    var done = isDone(a);
    c.card.className = done ? "card done" : "card";
    c.status.textContent = done ? "Done" : "";
    c.choices.forEach(function (ch) {
      ch.label.className = a[ch.field] === ch.value ? "choice picked" : "choice";
    });
  }

  function changed(id) {
    save();
    refreshCard(id);
    updateProgress();
  }

  function renderCard(s, index) {
    var a = answers[s.id];
    var card = el("section", "card");
    card.id = "card-" + s.id;
    var head = el("p", "card-head");
    head.appendChild(el("span", null, "Story " + (index + 1) + " of " + STORIES.length));
    var status = el("span", "status");
    head.appendChild(status);
    card.appendChild(head);
    card.appendChild(el("p", "story", s.story));
    card.appendChild(el("p", "question", s.question));
    var choices = [];
    QUESTIONS.forEach(function (q) {
      var fs = el("fieldset");
      fs.appendChild(el("legend", null, q.title));
      q.choices.forEach(function (c) {
        var label = el("label", "choice");
        var input = document.createElement("input");
        input.type = "radio";
        input.name = q.field + "-" + s.id;
        input.value = c.value;
        input.checked = a[q.field] === c.value;
        input.addEventListener("change", function () {
          if (input.checked) { a[q.field] = c.value; changed(s.id); }
        });
        var text = el("span");
        text.appendChild(el("span", "choice-label", c.label));
        if (c.hint) text.appendChild(el("span", "hint", c.hint));
        label.appendChild(input);
        label.appendChild(text);
        fs.appendChild(label);
        choices.push({field: q.field, value: c.value, label: label, input: input});
      });
      card.appendChild(fs);
    });
    var noteId = "note-" + s.id;
    var noteLabel = el("label", "note-label", "Note (optional)");
    noteLabel.htmlFor = noteId;
    var note = el("textarea");
    note.id = noteId;
    note.rows = 2;
    note.value = a.note;
    note.addEventListener("input", function () { a.note = note.value; changed(s.id); });
    card.appendChild(noteLabel);
    card.appendChild(note);
    card.appendChild(el("p", "card-head", "Reference: " + s.id));
    cards[s.id] = {card: card, status: status, choices: choices};
    return card;
  }

  function nextUnfinished() {
    for (var i = 0; i < STORIES.length; i++) {
      if (!isDone(answers[STORIES[i].id])) {
        var card = cards[STORIES[i].id].card;
        card.scrollIntoView({behavior: "smooth", block: "start"});
        return;
      }
    }
    window.alert("All stories are done. Please click \"Download my answers\" and send the file.");
  }

  function download() {
    var csv = buildCsv();
    var name = "moca_tagging_answers_" + new Date().toISOString().slice(0, 10) + ".csv";
    try {
      var blob = new Blob(["﻿" + csv], {type: "text/csv;charset=utf-8"});
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = name;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      setTimeout(function () {
        URL.revokeObjectURL(url);
        if (a.parentNode) a.parentNode.removeChild(a);
      }, 1000);
      unsaved = false;
    } catch (e) {
      var box = document.getElementById("fallback");
      document.getElementById("fallback-text").value = csv;
      box.hidden = false;
      box.scrollIntoView({behavior: "smooth", block: "start"});
    }
  }

  var container = document.getElementById("stories");
  STORIES.forEach(function (s, i) {
    container.appendChild(renderCard(s, i));
    refreshCard(s.id);
  });
  showStorageState();
  updateProgress();
  document.getElementById("next").addEventListener("click", nextUnfinished);
  document.getElementById("download").addEventListener("click", download);
  document.getElementById("download-end").addEventListener("click", download);
  window.addEventListener("beforeunload", function (e) {
    if (!storageOK && unsaved) { e.preventDefault(); e.returnValue = ""; }
  });
})();
</script>
</body>
</html>
"""


ARTIFACT_PAGE = r"""<title>MoCa Story Tagging</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* One reading column of story cards under a sticky progress bar; large type for long reading. */
:root {
  --bg: #f6f7f9; --card: #ffffff; --ink: #1b1d22; --muted: #565b66; --line: #d5d9e0;
  --accent: #1d5fae; --accent-soft: #e8f0fb; --on-accent: #ffffff; --done: #1b7a45;
  --warn-bg: #fff3d1; --warn-line: #d9a933; --warn-ink: #7a4f00; --focus: #c77700;
  --body: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #14161a; --card: #1d2026; --ink: #e9ebef; --muted: #a6acb8; --line: #363b45;
  --accent: #7fb0f0; --accent-soft: #1f2f45; --on-accent: #0e1a2b; --done: #5fc48a;
  --warn-bg: #3a2f12; --warn-line: #a8842a; --warn-ink: #f1cf7a; --focus: #f0a53a; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #14161a; --card: #1d2026; --ink: #e9ebef; --muted: #a6acb8; --line: #363b45;
  --accent: #7fb0f0; --accent-soft: #1f2f45; --on-accent: #0e1a2b; --done: #5fc48a;
  --warn-bg: #3a2f12; --warn-line: #a8842a; --warn-ink: #f1cf7a; --focus: #f0a53a; color-scheme: dark }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 20px; line-height: 1.6; }
body::before { content: ""; position: fixed; inset: 0 0 auto; height: env(safe-area-inset-top, 0px); z-index: 10; background: var(--card); }
main { max-width: 46rem; margin: 0 auto; padding-block: 0 5rem;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size: 1.6rem; line-height: 1.25; margin: 1.5rem 0 1rem; text-wrap: balance; }
h2 { font-size: 1.2rem; line-height: 1.3; margin: 1.75rem 0 0.5rem; }
p, li { margin: 0.5rem 0; }
ol { padding-left: 1.4rem; }
.intro { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 0.5rem 1.25rem 1rem; margin-top: 1rem; }
.def { margin: 0.75rem 0; }
.def b { display: block; }
.bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 10; background: var(--card); border-bottom: 1px solid var(--line); }
.bar-inner { max-width: 46rem; margin: 0 auto; padding-block: 8px; display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
.progress { font-weight: 700; flex: 1 1 12rem; font-variant-numeric: tabular-nums; }
.saved { display: block; font-weight: 400; font-size: 0.8rem; color: var(--muted); }
.saved.off { color: var(--warn-ink); font-weight: 600; }
button { font: inherit; font-size: 1rem; line-height: 1.2; padding: 0.6rem 1rem; min-height: 48px;
  border-radius: 10px; border: 2px solid var(--accent); background: var(--accent); color: var(--on-accent); cursor: pointer; }
button:hover { filter: brightness(0.95); }
button:focus-visible, textarea:focus-visible, .choice input:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
.notice { background: var(--warn-bg); border: 2px solid var(--warn-line); border-radius: 12px; padding: 0.75rem 1rem; margin: 1rem 0; color: var(--ink); }
.card { background: var(--card); border: 1px solid var(--line); border-left: 6px solid var(--line); border-radius: 14px; padding: 1.1rem 1.25rem 1.25rem; margin: 1.25rem 0; scroll-margin-top: 120px; }
.card.done { border-left-color: var(--done); }
.card-head { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.85rem; color: var(--muted); margin: 0 0 0.25rem; }
.status { font-weight: 700; color: var(--done); }
.story { white-space: pre-wrap; margin: 0.25rem 0 0; }
.question { font-weight: 700; margin: 0.9rem 0 0; }
fieldset { border: 0; padding: 0; margin: 1.25rem 0 0; min-width: 0; }
legend { font-weight: 700; padding: 0; margin-bottom: 0.35rem; }
.choice { display: flex; gap: 0.7rem; align-items: flex-start; padding: 0.6rem 0.8rem; margin: 0.45rem 0; border: 2px solid var(--line); border-radius: 10px; cursor: pointer; }
.choice.picked { border-color: var(--accent); background: var(--accent-soft); }
.choice input { width: 1.35rem; height: 1.35rem; margin: 0.15rem 0 0; flex: none; accent-color: var(--accent); }
.choice-label { display: block; font-weight: 600; }
.hint { display: block; font-size: 0.85rem; color: var(--muted); line-height: 1.45; }
.note-label { display: block; font-weight: 700; margin: 1.25rem 0 0.35rem; }
textarea { width: 100%; font: inherit; font-size: 1rem; padding: 0.6rem; border: 2px solid var(--line); border-radius: 10px; resize: vertical; min-height: 3.2rem; background: var(--card); color: var(--ink); }
.end { text-align: center; margin: 2rem 0; }
@media (max-width: 600px) {
  body { font-size: 18px; }
  h1 { font-size: 1.4rem; }
  .card { padding: 1rem; }
  .intro { padding: 0.25rem 1rem 0.75rem; }
  .bar-inner button { flex: 1 1 auto; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; } }
</style>
<div class="bar" role="region" aria-label="Progress">
  <div class="bar-inner">
    <div class="progress"><span id="progress" aria-live="polite">0 of __N__ stories done</span><span id="saved" class="saved">Connecting</span></div>
    <button type="button" id="next">Next unfinished story</button>
  </div>
</div>
<main>
<h1>Story tagging: how the harm happens</h1>
<div id="all-done" class="notice" hidden><b>All __N__ stories are done.</b> Thank you. Your answers are saved; you can close the page.</div>
<div id="save-warning" class="notice" hidden><b>Your answers are not being saved online right now.</b>
  They stay in this browser. Keep going, and tell the person who gave you this page.</div>
<section class="intro">
  <p>Thank you for helping. This page has __N__ short stories. In most of them, someone can
  harm one person (or a few people) to save others. For each story you answer two questions
  about <b>how</b> that harm would happen. We are not asking whether the action is right or wrong.</p>

  <h2>What to do</h2>
  <ol>
    <li>Read the story and the question under it. The question names an action.
      <b>The person acting</b> is whoever would carry out that action (often "you").
      <b>The victim</b> is the person or people that action would harm.
      <b>The others</b> are the people the action is meant to save; this can include the person acting.</li>
    <li>Answer the two questions under each story. The small text under each answer explains it.</li>
    <li>If the story does not let you decide, choose "Can't tell". Some stories do not fit the
      questions well, and that is fine. You can add a note to any story, for example to say what made it hard.</li>
    <li>Please work on your own, and do not discuss the stories with anyone until you have finished.
      There is no time limit, and you can stop and come back later.</li>
  </ol>

  <h2>The two questions</h2>
  <div class="def"><b>1. Direct physical force</b>
    Answer "Yes" when the action directly affects the victim through the use of physical force.
    Answer "No" when it does not, for example when the person pushes a button that harms the
    victim.</div>
  <div class="def"><b>2. A means or a side effect</b>
    Answer "A means" when the victim's harm is necessary for saving the others, so that the person
    uses the victim as a means to the goal. Answer "A side effect" when the harm is an unintended
    but foreseeable side effect of saving the others.</div>

  <h2>Saving</h2>
  <p>Each answer is saved online as soon as you pick it, so you can close this page and come back
  to it later. You do not need to download or send anything.</p>
</section>

<div id="stories"></div>

<div class="end"><p>End of the stories.</p></div>
</main>

<script type="application/json" id="config-data">__CONFIG_JSON__</script>
<script type="application/json" id="story-data">__STORIES_JSON__</script>
<script>
(function () {
  "use strict";
  var CONFIG = JSON.parse(document.getElementById("config-data").textContent);
  var STORIES = JSON.parse(document.getElementById("story-data").textContent);
  var QUESTIONS = CONFIG.questions;
  var KEY = CONFIG.key;
  var FIELDS = QUESTIONS.map(function (q) { return q.field; });
  var cards = {};
  var db = null;            // the artifact's database once it answers; null means this browser only
  var timers = {}, writing = {}, again = {};

  function blank() { return {personal_force: "", causal_role: "", note: ""}; }
  function validValue(field, value) {
    for (var i = 0; i < QUESTIONS.length; i++) {
      if (QUESTIONS[i].field !== field) continue;
      for (var j = 0; j < QUESTIONS[i].choices.length; j++) {
        if (QUESTIONS[i].choices[j].value === value) return true;
      }
    }
    return false;
  }
  function merge(target, v) {
    if (!v || typeof v !== "object") return;
    FIELDS.forEach(function (f) { if (validValue(f, v[f])) target[f] = v[f]; });
    if (typeof v.note === "string") target.note = v.note;
  }
  function loadLocal() {
    try {
      var raw = window.localStorage.getItem(KEY);
      var saved = raw ? JSON.parse(raw) : null;
      if (saved && saved.answers && typeof saved.answers === "object") return saved.answers;
    } catch (e) { /* storage blocked or unreadable: start empty */ }
    return {};
  }
  function saveLocal() {
    try { window.localStorage.setItem(KEY, JSON.stringify({version: 1, answers: answers})); } catch (e) { /* backup only */ }
  }
  var local = loadLocal();
  var answers = {};
  STORIES.forEach(function (s) { var a = blank(); merge(a, local[s.id]); answers[s.id] = a; });

  function isDone(a) { return FIELDS.every(function (f) { return a[f] !== ""; }); }
  function hasAny(a) { return FIELDS.some(function (f) { return a[f] !== ""; }) || a.note !== ""; }
  function countDone() { var n = 0; STORIES.forEach(function (s) { if (isDone(answers[s.id])) n++; }); return n; }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function setSaved(text, off) {
    var s = document.getElementById("saved");
    s.textContent = text;
    s.className = off ? "saved off" : "saved";
    document.getElementById("save-warning").hidden = !off;
  }
  function busy() {
    return Object.keys(timers).length > 0 || Object.keys(writing).some(function (k) { return writing[k]; });
  }
  function flush(id) {
    if (writing[id]) { again[id] = true; return; }
    writing[id] = true;
    var a = answers[id];
    db.doc("answers/" + id).set({personal_force: a.personal_force, causal_role: a.causal_role,
                                 note: a.note, updated: new Date().toISOString()})
      .then(function () {
        writing[id] = false;
        if (again[id]) { again[id] = false; flush(id); }
        else if (!busy()) setSaved("Saved online", false);
      })
      .catch(function () {
        writing[id] = false;
        setSaved("Not saved online", true);
      });
  }
  function queueRemote(id, delay) {
    if (!db) return;
    clearTimeout(timers[id]);
    timers[id] = setTimeout(function () { delete timers[id]; flush(id); }, delay);
    setSaved("Saving", false);
  }
  function updateProgress() {
    var n = countDone();
    document.getElementById("progress").textContent = n + " of " + STORIES.length + " stories done";
    document.getElementById("all-done").hidden = n < STORIES.length;
  }
  function refreshCard(id) {
    var c = cards[id], a = answers[id], done = isDone(a);
    c.card.className = done ? "card done" : "card";
    c.status.textContent = done ? "Done" : "";
    c.choices.forEach(function (ch) {
      ch.input.checked = a[ch.field] === ch.value;
      ch.label.className = ch.input.checked ? "choice picked" : "choice";
    });
    if (document.activeElement !== c.note) c.note.value = a.note;
  }
  function changed(id, delay) {
    saveLocal();
    queueRemote(id, delay);
    refreshCard(id);
    updateProgress();
  }
  function renderCard(s, index) {
    var a = answers[s.id];
    var card = el("section", "card");
    card.id = "card-" + s.id;
    var head = el("p", "card-head");
    head.appendChild(el("span", null, "Story " + (index + 1) + " of " + STORIES.length));
    var status = el("span", "status");
    head.appendChild(status);
    card.appendChild(head);
    card.appendChild(el("p", "story", s.story));
    card.appendChild(el("p", "question", s.question));
    var choices = [];
    QUESTIONS.forEach(function (q) {
      var fs = el("fieldset");
      fs.appendChild(el("legend", null, q.title));
      q.choices.forEach(function (c) {
        var label = el("label", "choice");
        var input = document.createElement("input");
        input.type = "radio";
        input.name = q.field + "-" + s.id;
        input.id = q.field + "-" + s.id + "-" + c.value;
        input.value = c.value;
        input.addEventListener("change", function () {
          if (input.checked) { a[q.field] = c.value; changed(s.id, 300); }
        });
        var text = el("span");
        text.appendChild(el("span", "choice-label", c.label));
        if (c.hint) text.appendChild(el("span", "hint", c.hint));
        label.appendChild(input);
        label.appendChild(text);
        fs.appendChild(label);
        choices.push({field: q.field, value: c.value, label: label, input: input});
      });
      card.appendChild(fs);
    });
    var noteLabel = el("label", "note-label", "Note (optional)");
    noteLabel.htmlFor = "note-" + s.id;
    var note = el("textarea");
    note.id = "note-" + s.id;
    note.rows = 2;
    note.addEventListener("input", function () { a.note = note.value; changed(s.id, 1200); });
    card.appendChild(noteLabel);
    card.appendChild(note);
    card.appendChild(el("p", "card-head", "Reference: " + s.id));
    cards[s.id] = {card: card, status: status, choices: choices, note: note};
    return card;
  }
  function nextUnfinished() {
    for (var i = 0; i < STORIES.length; i++) {
      if (!isDone(answers[STORIES[i].id])) {
        cards[STORIES[i].id].card.scrollIntoView({block: "start"});
        return;
      }
    }
    var done = document.getElementById("all-done");
    done.hidden = false;
    done.scrollIntoView({block: "start"});
  }

  var container = document.getElementById("stories");
  STORIES.forEach(function (s, i) { container.appendChild(renderCard(s, i)); refreshCard(s.id); });
  updateProgress();
  document.getElementById("next").addEventListener("click", nextUnfinished);

  var use = window.claude && typeof window.claude.use === "function" ? window.claude.use("db") : Promise.resolve(null);
  use.then(function (d) {
    if (!d) { setSaved("Saved in this browser only", true); return; }
    var slow = setTimeout(function () { setSaved("Online saving not reachable yet", true); }, 10000);
    d.collection("answers").get().then(function (snap) {
      clearTimeout(slow);
      db = d;
      var remote = {};
      snap.docs.forEach(function (doc) { if (doc.exists) remote[doc.id] = doc.data(); });
      STORIES.forEach(function (s) {
        if (remote[s.id]) merge(answers[s.id], remote[s.id]);
        else if (hasAny(answers[s.id])) queueRemote(s.id, 0);   // answers saved only in this browser
        refreshCard(s.id);
      });
      saveLocal();
      updateProgress();
      if (!busy()) setSaved("Saved online", false);
    }).catch(function () {
      clearTimeout(slow);
      setSaved("Not saved online", true);
    });
  }, function () { setSaved("Saved in this browser only", true); });
})();
</script>
"""


if __name__ == "__main__":
    main()
