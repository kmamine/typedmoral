# TypedMoral run log

Every run appends one line: date, what ran, on what, issues.

| date | what ran | on what | issues |
|------|----------|---------|--------|
| 2026-10-24 | `scripts/download_raw.py` (all four sources) | OSF 3hvt2 (tdqrn, wt6mc, q5dk4), HF MoralExceptQA, GitHub MoCa, AI2 Scruples tarballs | none; 8 files + extracted SharedResponses.csv (11,601,104,964 B) recorded in data/raw/MANIFEST.json, read-only; re-run skips all |
| 2026-10-24 | `python -m typedmoral.ingest.moral_machine --report` (8 hash buckets, 13 min) | data/raw/moral_machine/SharedResponses.csv | pairing: 33,953,466 pairs, 2,425,349 unpaired IDs, 0 multi, 37 inconsistent; 32,753,522 pairs after ScenarioTypeStrict == ScenarioType. Cells n>=200: exact 18,270 (of 8,517,588; median n 474 among kept), coarse 207 (of 207; all >= 2,727). Spec's ~900 matches neither. OWNER GATE: mm_cell_definition left null |
