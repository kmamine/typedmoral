# TypedMoral run log

Every run appends one line: date, what ran, on what, issues.

| date | what ran | on what | issues |
|------|----------|---------|--------|
| 2026-10-24 | `scripts/download_raw.py` (all four sources) | OSF 3hvt2 (tdqrn, wt6mc, q5dk4), HF MoralExceptQA, GitHub MoCa, AI2 Scruples tarballs | none; 8 files + extracted SharedResponses.csv (11,601,104,964 B) recorded in data/raw/MANIFEST.json, read-only; re-run skips all |
| 2026-10-24 | `python -m typedmoral.ingest.moral_machine --report` (8 hash buckets, 13 min) | data/raw/moral_machine/SharedResponses.csv | pairing: 33,953,466 pairs, 2,425,349 unpaired IDs, 0 multi, 37 inconsistent; 32,753,522 pairs after ScenarioTypeStrict == ScenarioType. Cells n>=200: exact 18,270 (of 8,517,588; median n 474 among kept), coarse 207 (of 207; all >= 2,727). Spec's ~900 matches neither. OWNER GATE: mm_cell_definition left null |
| 2026-10-24 | `python -m typedmoral.ingest.moral_machine --build-cells` (exact, min_n 200, 8 buckets) then re-render from parquet after a verb-agreement fix | data/raw/moral_machine/SharedResponses.csv -> data/interim/mm_cells_exact.parquet (18,270 cells), mm_items.jsonl (900) | sampled per ScenarioType: Age 173, Fitness 172, Gender 172, Social Status 172, Species 172, Random 14 (all), Utilitarian 25 (all). Tags: clear 89, ambiguous 15, none 796. ISSUE: 42 of 18,270 cells (Utilitarian 20/25, Random 14/14, Species 8) have n_stay = 0 or n; e.g. cell mm-exact-009abaa0e0bc: 1,121 of 1,122 responses from UserID 250866614 (no country; ~54k rows overall). Per-user dedup/cap needs an owner decision |
