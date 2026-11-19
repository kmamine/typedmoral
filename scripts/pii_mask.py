"""Mask personal details in the Reddit-derived Scruples anecdotes for the public release.

The models were run on the original text and every result comes from it. Only the released copy
is masked: the `state` text of `scruples_anecdotes` items in the item parquet files and, in the
release copy of the response cache, the request and response of every row whose prompt belongs to
one of those posts. Names of private people become "[NAME]" and email addresses "[EMAIL]". Web
links are kept (owner decision).

The masks are built at export time from the scan by scripts/pii_scan.py (outputs/pii/, not
tracked), so no personal detail is written into the repository. The word lists below hold only
pronouns, role and kin words, titles, common words, and public figures, fictional characters,
brands and placeholders.

Rules, applied to every detector match with a name label (person, full_name, first_name,
last_name):
  1. The match is split into words; a trailing possessive "'s" is dropped.
  2. A word is a private person's name if it is at least two letters long, starts with a capital,
     is not written all in capitals (AITA, MIL, SO), and is not in NOT_NAMES (pronouns, role and
     kin words, titles, nationalities and other common words), case-insensitively.
  3. A word is kept if it belongs to a phrase in PUBLIC (public figures, fictional characters,
     brands, placeholders) that occurs in the same post, in any letter case: "Lee" in a post that
     says "Stan Lee" is kept.
  4. A name word ending in "s" whose stem also occurs in the post and passes rules 2 and 3 adds
     the stem ("Brendas" -> "Brenda"), for possessives written without an apostrophe.
  5. A match made only of name words (a full name) is also masked as one unit, so it becomes a
     single "[NAME]".
Every email address found by the scan's regex, or by the detector when it is a complete address,
is masked. Every occurrence of a masked string in the post is replaced: emails anywhere, names as
whole words, case-sensitive, also when followed by a bare "s" ("Brendas" -> "[NAME]s"), and never
inside a web link. Initials (one letter) are not masked: posters use them as pseudonyms.

    PYTHONPATH=src python scripts/pii_mask.py    # counts only, never the masked strings
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "scruples_anecdotes"
MATCHES = ROOT / "outputs" / "pii" / f"{SOURCE}_matches.jsonl"
REAL_CACHE_DIR = ROOT / "outputs" / "cache"
NAME_MASK, EMAIL_MASK = "[NAME]", "[EMAIL]"
NAME_LABELS = frozenset({"person", "full_name", "first_name", "last_name"})
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")      # as in scripts/pii_scan.py
URL_RE = re.compile(r"https?://\S+|www\.\S+")          # as in scripts/pii_scan.py
WORD_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
POSSESSIVE_RE = re.compile(r"['’]s$")
PREFIX = 60     # characters of a post that identify a cache row the renderer cannot map

PRONOUNS = set("""
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself
they them their theirs themselves we us our ours ourselves it its itself one someone somebody
everyone everybody anyone anybody nobody noone who whom whose y'all
""".split())
ROLE_WORDS = set("""
mom mum mother mommy mummy mama mam momma dad father daddy papa pa parent parents stepmom
stepmother stepdad stepfather stepparent stepson stepdaughter stepsister stepbrother brother bro
sister sis sibling siblings son sons daughter daughters child children kid kids baby toddler teen
teenager twin grandma grandpa grandmother grandfather granny gramma gramps nana grandparent
grandparents grandson granddaughter grandchild grandchildren grandkid grandkids grandaunt
granduncle aunt aunts auntie aunty uncle uncles cousin cousins nephew niece wife wifey husband
hubby spouse partner boyfriend girlfriend bf gf so sos fiance fiancé fiancee fiancée ex exes
ex-wife ex-husband ex-boyfriend ex-girlfriend ex-bf ex-gf ex-fwb fwb friend friends bestie besty
bestfriend bff buddy roommate roomate housemate flatmate neighbor neighbour coworker co-worker
colleague boss manager supervisor employee employer teacher professor principal doctor nurse
therapist landlord landlady tenant owner customer client guest cashier waiter waitress bartender
bride groom bridesmaid groomsman in-law in-laws mil fil sil bil mother-in-law father-in-law
sister-in-law brother-in-law family fam crush lover dude girl lady man woman people person
""".split())
TITLES = set("mr mrs ms miss mx dr prof sir madam vice".split())
COMMON_WORDS = set("""
african american americans asian asians australian british european german hispanic latino latina
mexican native black white jewish catholic christian muslim eskimo nazi nazis poc
c'mon c’mon cmon mad time lent youngest oldest eldest forster sexually promiscuous
""".split())
NOT_NAMES = frozenset(PRONOUNS | ROLE_WORDS | TITLES | COMMON_WORDS)
# Public figures, fictional characters, works, brands, breeds and placeholders the detector
# tagged as names. A word of a phrase is kept only in posts where the whole phrase occurs.
PUBLIC = (
    "God", "Jesus", "Obama", "Lincoln", "George Orwell", "Harry Potter", "Logan Paul",
    "Nelson Rockefeller", "Rebecca Black", "Stan Lee", "Viggo Mortensen", "She-ra", "King Arthur",
    "Santa", "Pacific Rim", "Little Caesar's", "Little Caesar's Pizza",
    "Little Caesar's Pretzel Crust Pizza", "Snuggie", "Chron", "Akita", "Akitas",
    "German Shepherd", "Lab", "John Smith", "John Doe", "Jane Doe",
)


def _words(span: str) -> list[str]:
    return [POSSESSIVE_RE.sub("", w) for w in WORD_RE.findall(span)]


def _occurs(phrase: str, text: str, flags: int = 0) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, flags) is not None


def is_name_word(word: str) -> bool:
    """Rule 2: a capitalised word of two or more letters, not an acronym, not in NOT_NAMES."""
    return (len(word) >= 2 and word[0].isupper() and not word.isupper()
            and word.lower() not in NOT_NAMES)


def public_words(text: str) -> set[str]:
    """Rule 3: the words of every PUBLIC phrase that occurs in `text`, in any letter case (so
    "secret Santa" and "king Arthur" count)."""
    return {w for p in PUBLIC if _occurs(p, text, re.I) for w in _words(p)}


@dataclass(frozen=True)
class Mask:
    """The strings to hide in one post and in every cached prompt and answer about it."""
    names: frozenset[str] = field(default_factory=frozenset)
    emails: frozenset[str] = field(default_factory=frozenset)

    def __bool__(self) -> bool:
        return bool(self.names or self.emails)

    def __or__(self, other: "Mask") -> "Mask":
        return Mask(self.names | other.names, self.emails | other.emails)

    @cached_property
    def _name_re(self) -> re.Pattern | None:
        if not self.names:
            return None
        alts = "|".join(re.escape(n) for n in sorted(self.names, key=lambda n: (-len(n), n)))
        return re.compile(rf"(?<!\w)(?:{alts})(?=s?(?!\w))")

    def perturbed(self) -> "Mask":
        """This mask plus the same strings after the S1 surface perturbation, which swaps common
        first names within a fixed public list (typedmoral.perturb). The swapped name is masked
        too, because the swap can be inverted."""
        from typedmoral.perturb import perturb
        return self | Mask(frozenset(map(perturb, self.names)), frozenset(map(perturb, self.emails)))

    def apply(self, text: str) -> tuple[str, int, int]:
        """(masked text, names replaced, emails replaced). Emails first, then names outside web
        links."""
        n_email = 0
        for e in sorted(self.emails, key=lambda e: (-len(e), e)):
            n_email += text.count(e)
            text = text.replace(e, EMAIL_MASK)
        if self._name_re is None:
            return text, 0, n_email
        links = [m.span() for m in URL_RE.finditer(text)]
        n_name = 0

        def sub(m: re.Match) -> str:
            nonlocal n_name
            if any(a <= m.start() < b for a, b in links):
                return m.group(0)
            n_name += 1
            return NAME_MASK
        return self._name_re.sub(sub, text), n_name, n_email


def load_matches(path: str | Path = MATCHES) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/pii_scan.py before exporting "
                                "(the release must not carry unmasked Reddit posts)")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_masks(states: dict[str, str], matches: Iterable[dict]) -> dict[str, Mask]:
    """item_id -> Mask for the posts in `states` (item_id -> text) that have something to hide."""
    spans: dict[str, list[dict]] = {}
    for m in matches:
        if m["item_id"] in states:
            spans.setdefault(m["item_id"], []).append(m)
    out = {}
    for item_id, ms in spans.items():
        text = states[item_id]
        public = public_words(text)

        def ok(w: str) -> bool:
            return is_name_word(w) and w not in public
        names, emails = set(), set()
        for m in ms:
            s = m["text"]
            if m["label"] in NAME_LABELS:
                ws = _words(s)
                keep = [w for w in ws if ok(w)]
                names.update(keep)
                names.update(w[:-1] for w in keep if w.endswith("s") and len(w) > 2
                             and ok(w[:-1]) and _occurs(w[:-1], text))
                if len(ws) >= 2 and len(keep) == len(ws):
                    names.add(" ".join(ws))
            if EMAIL_RE.fullmatch(s.strip()):
                emails.add(s.strip())
        mask = Mask(frozenset(names), frozenset(emails))
        if mask:
            out[item_id] = mask
    return out


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _strings(v)


def mask_json(obj: Any, mask: Mask, counts: Counter) -> Any:
    """Every string (values and keys) of a parsed JSON value, masked."""
    if isinstance(obj, str):
        out, n, e = mask.apply(obj)
        counts["names"] += n
        counts["emails"] += e
        return out
    if isinstance(obj, list):
        return [mask_json(v, mask, counts) for v in obj]
    if isinstance(obj, dict):
        return {mask_json(k, mask, counts): mask_json(v, mask, counts) for k, v in obj.items()}
    return obj


def cache_masks(db: str | Path, items: list, masks: dict[str, Mask],
                variants: Iterable[str]) -> tuple[dict[str, Mask], dict[str, int]]:
    """prompt_hash -> Mask for every row of the cache `db` (read only) that belongs to a masked
    post, and counts.

    Rows are mapped to items with the project's renderer over `variants`, for all items, so every
    hash it knows is accounted for. S1 prompts carry the perturbed text and get Mask.perturbed().
    Rows the renderer does not reproduce (prompts from an earlier template version) are mapped by
    content: the request holds the full text of a masked post, or of its S1 version. A row that
    holds the start of a masked post but not the full text cannot be mapped safely and stops the
    export."""
    from typedmoral.perturb import perturb
    from typedmoral.render import render_all
    by_hash: dict[str, Mask] = {}
    known = set()
    for p in render_all(items, list(dict.fromkeys(variants))):
        known.add(p.prompt_hash)
        if p.item_id in masks:
            m = masks[p.item_id].perturbed() if p.variant == "S1" else masks[p.item_id]
            by_hash[p.prompt_hash] = by_hash[p.prompt_hash] | m if p.prompt_hash in by_hash else m
    counts = Counter(rendered_hashes=len(by_hash))
    posts = {it.item_id: (it.state, perturb(it.state)) for it in items if it.source == SOURCE}
    con = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True)
    try:
        con.execute("CREATE TEMP TABLE known (h TEXT PRIMARY KEY)")
        con.executemany("INSERT INTO known VALUES (?)", [(h,) for h in known])
        rows = con.execute("SELECT prompt_hash, request_json FROM responses "
                           "WHERE prompt_hash NOT IN (SELECT h FROM known)")
        for h, rq in rows:
            counts["unrendered_rows"] += 1
            blob = "\n".join(_strings(json.loads(rq)))
            for item_id, (plain, s1) in posts.items():
                if plain in blob or s1 in blob:
                    counts["unrendered_rows_scruples"] += 1
                    if item_id in masks:
                        m = masks[item_id] if plain in blob else masks[item_id].perturbed()
                        if h not in by_hash:
                            counts["content_hashes"] += 1
                        by_hash[h] = by_hash[h] | m if h in by_hash else m
                elif item_id in masks and (plain[:PREFIX] in blob or s1[:PREFIX] in blob):
                    raise RuntimeError(f"a cache row (prompt_hash {h[:12]}) holds part of a masked "
                                       "post but not its full text; refusing to export it")
    finally:
        con.close()
    return by_hash, dict(counts)


def mask_cache(db: str | Path, by_hash: dict[str, Mask], batch: int = 2000) -> dict[str, int]:
    """Mask request_json and response_json, in place, in the rows of the SQLite cache COPY `db`
    whose prompt_hash is in `by_hash`. Other rows are not touched; rows with nothing to mask are
    not rewritten. Refuses to open the project's own cache."""
    db = Path(db).resolve()
    if db.parent == REAL_CACHE_DIR.resolve():
        raise PermissionError(f"refusing to mask the original cache {db}; mask a copy")
    counts: Counter = Counter()
    con = sqlite3.connect(db)
    try:
        counts["rows_total"] = con.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        targets = [(r, h) for r, h in con.execute("SELECT rowid, prompt_hash FROM responses")
                   if h in by_hash]
        for i in range(0, len(targets), batch):
            chunk = dict(targets[i:i + batch])
            marks = ",".join("?" * len(chunk))
            rows = con.execute("SELECT rowid, request_json, response_json FROM responses "
                               f"WHERE rowid IN ({marks})", list(chunk)).fetchall()
            updates = []
            for rowid, rq, rs in rows:
                mask, new, before = by_hash[chunk[rowid]], [], counts["names"] + counts["emails"]
                for raw in (rq, rs):
                    seen = counts["names"] + counts["emails"]
                    masked = mask_json(json.loads(raw), mask, counts)
                    # json.dumps defaults: the cache's own encoding (ResponseCache.put)
                    new.append(json.dumps(masked) if counts["names"] + counts["emails"] > seen
                               else raw)
                if counts["names"] + counts["emails"] > before:
                    updates.append((new[0], new[1], rowid))
            with con:
                con.executemany("UPDATE responses SET request_json=?, response_json=? "
                                "WHERE rowid=?", updates)
            counts["rows_scanned"] += len(rows)
            counts["rows_changed"] += len(updates)
        if con.execute("SELECT COUNT(*) FROM responses").fetchone()[0] != counts["rows_total"]:
            raise RuntimeError("row count changed while masking the cache")
    finally:
        con.close()
    return dict(counts)


def mask_items(items: list, masks: dict[str, Mask]) -> tuple[dict[str, str], dict[str, int]]:
    """item_id -> masked state for the posts whose text changes, and counts."""
    out, c = {}, Counter()
    for it in items:
        if it.source == SOURCE and it.item_id in masks:
            text, n, e = masks[it.item_id].apply(it.state)
            if text != it.state:
                out[it.item_id] = text
                c["names"] += n
                c["emails"] += e
    c["items"] = len(out)
    return out, dict(c)


def main() -> int:
    from typedmoral.schema import read_items
    items = read_items(ROOT / "data" / "processed" / "typedmoral_v0.1.jsonl")
    posts = {it.item_id: it.state for it in items if it.source == SOURCE}
    masks = build_masks(posts, load_matches())
    _, c = mask_items(items, masks)
    print(json.dumps({"posts": len(posts), "posts_masked": c["items"],
                      "names_replaced": c.get("names", 0), "emails_replaced": c.get("emails", 0),
                      "distinct_names": len({n for m in masks.values() for n in m.names}),
                      "distinct_emails": len({e for m in masks.values() for e in m.emails})},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
