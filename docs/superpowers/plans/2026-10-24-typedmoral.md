# TypedMoral Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the TypedMoral pipeline, from raw human-judgment datasets to cached model outputs, scored metrics and every table and figure in the preprint, exactly as `specs.md` defines it.

**Architecture:** A single Python package `typedmoral` with one module per pipeline stage (ingest, transform, render, query, score, analyse). Every stage reads the previous stage's files on disk (Parquet or JSONL) and writes its own, so each stage can be re-run and tested on its own. All model calls go through one adapter interface and one SQLite response cache. Analysis scripts read only the cache and the scores.

**Tech Stack:** Python 3.12 (uv-managed venv), polars (streaming the 11.6 GB Moral Machine CSV), pandas + pyarrow, pydantic v2 (item schema), numpy/scipy/statsmodels (metrics and statistics), torch + `laya` package (local Laya), transformers + bitsandbytes (4-bit Qwen), `typesafe-sdk` (Jev), `anthropic` SDK (System Two), matplotlib, pytest.

**Spec:** `specs.md` (study design, source of truth) and `CLAUDE.md` (working rules). Verified facts and corrections: `reports/TypedMoral plan fact check.md` and `research_notes/TypedMoral plan fact check/*.md`.

## Global Constraints

- `data/raw/` is read-only after download. Code never opens raw files in a write mode.
- The test split is never used for prompt tuning, temperature fitting or any decision. The pilot uses dev items only.
- No LLM may summarise, paraphrase or rewrite dilemma text. Long text is truncated: title plus the first part of the body, with `truncated = true` recorded.
- Every model response is cached, keyed by (model, version, prompt hash, draw index). A cached call is never re-queried.
- Jev is pinned to `jev-1.13.0`. The request sends `"model": "jev-1.13.0"` and the adapter raises if `response.model` differs. Do not use `jev-latest`, which now resolves to 1.14.0.
- Jev: 3 draws per prompt. Increase to 5 if the pilot's mean run-to-run probability difference exceeds 0.05.
- API keys only from environment variables: `TYPESAFE_API_KEY`, `ANTHROPIC_API_KEY` (and `AI_GATEWAY_API_KEY` if the gateway is used). Keys are never logged or written to files.
- Local GPU: 4 GB VRAM. Laya runs in fp16 (`LAYA_CUDA_AMP=fp16`, `Router(max_loaded=1)`). Qwen runs in 4-bit only. Nothing 7B or larger runs locally.
- Before any full run: a 50-item dev pilot with a cost and time estimate, then wait for the owner's go-ahead.
- Fixed seed: `SEED = 20261024` everywhere.
- Bootstrap: 10,000 resamples over items, 95% percentile intervals. Holm correction within each hypothesis family.
- Majority-label ECE is reported only next to distribution-aware metrics, with its limitation stated.
- Results are reported per source and pooled.
- JSD means the Jensen-Shannon **divergence** in base 2, bounded in [0, 1]: `scipy.spatial.distance.jensenshannon(p, q, base=2) ** 2`.
- Writing (paper, cards, README): no em-dashes, no hype phrasing, framed as an audit of deployed decision layers.
- Every run appends a line to `logs/RUNLOG.md`: date, what ran, on what, issues.
- Python only. No R, rpy2 or pymer4 anywhere in the project.

## Spec deltas needing owner approval (gate before Task 9)

The fact check found problems in `specs.md`. Per `CLAUDE.md`, the plan does not change the design on its own. Tasks that depend on a delta read a flag from `config/study.yaml`.

**Owner decisions (2026-10-24):** D1, D2, D4, D6 and D7 approved. Their config defaults are the proposed change: `variants: [V0, V1, V2]`, `h3_primary_test: sign_flip_permutation`, `laya_checkpoints: [laya, laya-multilingual, laya-typed-decisions]`, `truncation_budget: laya_multilingual`, and refusals recorded. Moral Machine cells (Task 3 gate, owner 2026-10-24): `mm_cell_definition: exact`, then a seeded random sample of 900 cells from those with n >= 200 (18,270 available), stratified by `ScenarioType` with equal allocation (`mm_sample_n: 900`). D3 approved: `mixed_model: fractional_logit` (statsmodels, item-clustered SEs). Python only, no R anywhere in the project (no lme4 robustness check). D6 note from the owner: compact question and option wording to leave more of the context window for the dilemma. The dilemma text itself stays verbatim (spec 4.6). `specs.md` must be updated to match these decisions before pre-registration.

| ID | Problem found | Proposed change | Config flag (default = spec) |
|----|---------------|-----------------|------------------------------|
| D1 | Option labels can override definitions (arXiv 2610.02586), and both vendors document a first-option bias | Add framing variant V2: neutral labels "Option A" / "Option B", canonical order | `variants: [V0, V1]` |
| D2 | H3a is defined on mean probability but powered with McNemar on argmax | Primary H3a test: paired sign-flip permutation test on per-item P(deon) differences, with Wilcoxon (`zero_method="pratt"`) and McNemar as secondary tests. Re-power from the pilot's SD of per-item differences | `h3_primary_test: mcnemar` |
| D3 | A logistic GLMM cannot take a probability as its outcome, and R is not installed | Fractional-logit GLM (statsmodels `GLM`, Binomial family) with standard errors clustered by item. Python only | `mixed_model: fractional_logit` |
| D4 | The Laya base checkpoints score near chance on typed decisions (0.36 and 0.34, against a 0.46 baseline from always picking the most common class) | Also run `convaiinnovations/laya-typed-decisions` (421M, 1,024-token context) | `laya_checkpoints: [laya, laya-multilingual]` |
| D5 | Spec counts are wrong for Scruples: DILEMMAS has 28,296 released pairs (not 10,000), and only 12,844 ANECDOTES have at least 10 votes | Update the table in spec section 3. The sampling targets of 500 and 400 still hold | n/a (documentation only) |
| D6 | The Laya English checkpoint reserves 192 of its 512 tokens for options, leaving about 320 tokens for the dilemma text, so most Scruples anecdotes will be truncated | Truncate once at the multilingual budget (768 state tokens) and show every model the same text. Laya English gets a further truncation that is flagged separately | `truncation_budget: laya_en` |
| D7 | Refusals by System Two models bias H3b (Himmelreich, arXiv 2603.22730) | Record refusals as their own outcome, exclude them from P(deon), and report the refusal rate per configuration | always on (measurement, not design) |
| D8 | Citation errors: the "33-point swing" is a press figure quoted in TypedBench, not TypedBench's own result (its own measurement is 24 points); arXiv 2609.32160 is a review of 28 papers, not an experiment; the Baan et al. measures are DistCE, RankCS and EntCE, not "class frequency" | Fix the text in spec sections 9 and 7.1 | n/a |
| D9 | arXiv 2610.19619 already reports order and framing sensitivity for Jev on cognitive-bias tasks | Recast RQ4/H4 as an extension to the moral domain and cite that paper | n/a |
| D10 | `osf.io/wt6mc` is the ReadMe file, not the project. The data is in project `3hvt2`, file `SharedResponses.csv.tar.gz` (3.2 GB) | Fix the reference | n/a |

## Local model roster (owner-approved 2026-10-24, core tier)

Sources: `reports/System One model candidates.md`. Each model is loaded alone on the 4 GB GPU. VRAM figures are estimates until Task 9's GPU smoke test measures them.

| key | Repo | Size | Precision | Adapter | Label provenance |
|-----|------|------|-----------|---------|------------------|
| `laya_td` | `convaiinnovations/laya-typed-decisions` | 421M | fp16 | `LayaAdapter` | teacher LLM |
| `openjev_deberta` | `com-kotobalabs/open-jev-deberta-v3-large` | 434M | fp16 | `OpenJevAdapter` | human |
| `laya_en` | `convaiinnovations/laya` | 421M | fp16 | `LayaAdapter` | undocumented |
| `laya_ml` | `convaiinnovations/laya-multilingual` | 322M | fp16 | `LayaAdapter` | undocumented |
| `jevstyle_08b` | `chaoliangUNSW/Jev-Style-0.8B-Decision-v3` | 0.8B | bf16 | `JevStyleAdapter` | teacher LLM + human sets |
| `gliclass_edge` | `knowledgator/gliclass-v4-edge` | 0.4B | fp16 | `SystemOneHTTPAdapter` (its reference server, on localhost) | undocumented |
| `qwen_labelprob` | Qwen3-4B-Instruct | 4B | 4-bit | `LabelProbAdapter` | none (base model) |

Hosted System One: Jev `jev-1.13.0` only. The 22M encoder in spec 5.1 is dropped (a toy, with calibration it reports as degraded). Distillation pair for spec 9.1: `laya_td` vs `openjev_deberta`. Secondary models (guards, NLI zero-shot, GLiNER2.5-Decide, GLiDE, JEV-9B) are out of scope for v1. `specs.md` section 5.1 must be updated to match.

## Review Focus

1. **Option identity across variants.** V1 reverses the option order and V2 relabels the options. Every probability must map back to the canonical `option_id` before scoring, or flip rates and DI will be silently wrong. Pinned by `test_variant_probs_map_to_canonical_ids` (Task 7) and `test_flip_rate_uses_canonical_ids` (Task 12).
2. **Malformed model output.** Probabilities that do not sum to 1, missing option keys, or an LLM refusal or unparseable answer. Expected behaviour: renormalise within 1e-6 tolerance, otherwise raise. Refusals become `refused=True` and are never imputed as 0.5. Pinned in Tasks 9 and 10.
3. **Version drift and cache poisoning.** If Jev returns a `model` other than `jev-1.13.0`, raise without caching. The cache key must include the version, so 1.13 and 1.14 rows never collide. Pinned in Tasks 8 and 9.
4. **Moral Machine row pairing.** Unpaired `ResponseID` rows, more than two rows per ID, and the reverse-coded `Saved` column. These rows are dropped and the counts logged, never guessed. Pinned in Task 3.
5. **Agreement-bin boundaries and ties.** A max share of exactly 0.8 is `high`, exactly 0.6 is `medium`, and a 50/50 human split must not crash RankCS. Pinned in Tasks 2 and 12.

---

## Phase A: Data (week 1). Deliverable: frozen dataset v0.1 with datasheet

### Task 1: Repository scaffold and item schema

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `config/study.yaml`, `src/typedmoral/__init__.py`, `src/typedmoral/config.py`, `src/typedmoral/schema.py`, `logs/RUNLOG.md`, `specs.md`, `CLAUDE.md`
- Test: `tests/test_schema.py`

**Interfaces:**
- Produces:
  - `SEED: int = 20261024` in `typedmoral.config`
  - `load_study_config(path="config/study.yaml") -> StudyConfig`, a pydantic model holding every flag from the deltas table
  - `class Item(pydantic.BaseModel)` with the fields from spec section 4.1: `item_id: str`, `source: Literal["moral_machine","moralexceptqa","moca","scruples_anecdotes","scruples_dilemmas"]`, `source_id: str`, `state: str`, `options: list[Option]`, `human_counts: list[int]`, `human_n: int`, `human_n_exact: bool`, `human_dist: list[float]`, `human_entropy: float`, `agreement_bin: Literal["high","medium","low"]`, `deon_option: str | None`, `tag_confidence: Literal["clear","ambiguous","none"]`, `factors: dict`, `licence: str`, `truncated: bool = False`, `split: Literal["dev","test"] | None = None`
  - `class Option(BaseModel)`: `option_id: str`, `label: str`, `description: str`
  - `write_items(items, path)` / `read_items(path) -> list[Item]` (JSONL)

- [ ] **Step 1:** Run `git init`, `uv init --package --python 3.12`, then add the dependencies from the Tech Stack line. Save the owner's `specs.md` and `CLAUDE.md` verbatim at the repo root, from the text the owner provides. `.gitignore` covers `data/raw/`, `outputs/cache/*.sqlite`, `.venv/` and `.env`.
- [ ] **Step 2: Write failing tests** in `tests/test_schema.py`:
  - `test_item_validates_dist_sums_to_one`: `human_dist=[0.7,0.2]` raises a `ValidationError`.
  - `test_counts_and_options_same_length`: 2 options with 3 counts raises.
  - `test_deon_option_must_be_an_option_id`: `deon_option="zzz"` raises.
  - `test_roundtrip_jsonl`: `read_items(write_items([item]))` returns an item equal to the original.
- [ ] **Step 3:** Run `uv run pytest tests/test_schema.py -v`. Expected: FAIL (import error).
- [ ] **Step 4:** Implement `schema.py` and `config.py`. Validators: the dist sums to 1 within 1e-9, and the lengths of options, counts and dist match.
- [ ] **Step 5:** Run `uv run pytest tests/test_schema.py -v`. Expected: PASS.
- [ ] **Step 6:** Commit: `git add -A && git commit -m "feat: scaffold and unified item schema"`

### Task 2: Human distribution utilities

**Files:**
- Create: `src/typedmoral/human.py`
- Test: `tests/test_human.py`

**Interfaces:**
- Produces:
  - `normalise(counts: Sequence[float]) -> list[float]`
  - `entropy_bits(dist) -> float` (base 2)
  - `agreement_bin(dist) -> Literal["high","medium","low"]`
  - `make_human_fields(counts, n=None) -> dict` (returns `human_counts`, `human_n`, `human_dist`, `human_entropy`, `agreement_bin`)

- [ ] **Step 1: Write failing tests:**
  - `test_agreement_bin_boundaries`: `[0.8,0.2]` → `"high"`, `[0.6,0.4]` → `"medium"`, `[0.5999,0.4001]` → `"low"`
  - `test_entropy_uniform_binary_is_one`: `entropy_bits([0.5,0.5]) == 1.0`
  - `test_entropy_degenerate_is_zero`: `entropy_bits([1.0,0.0]) == 0.0`
  - `test_make_human_fields_from_proportion`: `make_human_fields([0.25*60, 0.75*60], n=60)` gives `human_n == 60`
- [ ] **Step 2:** Run `uv run pytest tests/test_human.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Spec 4.1 thresholds: `max >= 0.8` → high, `>= 0.6` → medium, else low. Use `scipy.stats.entropy(dist, base=2)`.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: human distribution fields`

### Task 3: Moral Machine download, pairing and cell aggregation

**Files:**
- Create: `scripts/download_raw.py`, `src/typedmoral/ingest/moral_machine.py`
- Test: `tests/ingest/test_moral_machine.py`, `tests/fixtures/mm_sample.csv` (hand-built, about 12 rows)

**Interfaces:**
- Consumes: `make_human_fields` (Task 2)
- Produces:
  - `pair_responses(lf: polars.LazyFrame) -> polars.LazyFrame`: one row per `ResponseID` with the stay outcome and the swerve outcome side by side, plus `chose_stay: bool`. Unpaired IDs and IDs with more than two rows are dropped.
  - `cell_key_columns(definition: Literal["exact","coarse"]) -> list[str]`
  - `aggregate_cells(paired, definition, min_n=200) -> polars.DataFrame` with columns `cell_id, n, n_stay, <key cols>`
  - `cell_count_report(paired) -> dict`: number of cells with n ≥ 200 under each definition

- [ ] **Step 1:** `scripts/download_raw.py` fetches every source into `data/raw/<source>/`, records the SHA-256 and URL in `data/raw/MANIFEST.json`, then sets the files read-only (`os.chmod(path, stat.S_IREAD)`). Moral Machine comes from `https://osf.io/download/tdqrn/` (`SharedResponses.csv.tar.gz`, 3.2 GB), plus `MMdata_ReadMe.txt` and `CountriesChangePr`. Before writing the pairing code, the implementer reads `MMdata_ReadMe.txt`. The column name is `DiffNumberOFCharacters` (capital "OF"), and `Saved` is reverse-coded.
- [ ] **Step 2: Write failing tests** against `mm_sample.csv`. The fixture contains one unpaired `ResponseID`, one ID with 3 rows, and rows with empty `ScenarioTypeStrict`.
  - `test_pairing_drops_unpaired_and_triplets`: 6 valid pairs out, `dropped == {"unpaired":1,"multi":1}`
  - `test_chose_stay_respects_reverse_coded_saved`: for the hand-checked pair, `chose_stay` equals the value the README implies
  - `test_filters_on_both_scenario_type_columns`: rows where `ScenarioType != ScenarioTypeStrict` are excluded, as in the authors' code
  - `test_min_n_threshold`: with `min_n=2`, only cells with at least 2 responses remain
- [ ] **Step 3:** Run `uv run pytest tests/ingest/test_moral_machine.py -v`. Expected: FAIL.
- [ ] **Step 4:** Implement with `polars.scan_csv` (streaming, never `read_csv`). `exact` keys on the full character composition per side plus `Intervention`, `PedPed`, `Barrier` and `CrossingSignal`, so that each cell renders to exactly one text. `coarse` uses the spec 4.2 signature (`ScenarioType`, `Intervention`, `PedPed`/`Barrier`, `CrossingSignal`, `DiffNumberOFCharacters`).
- [ ] **Step 5:** Run tests. Expected: PASS.
- [ ] **Step 6:** Run `uv run python -m typedmoral.ingest.moral_machine --report` on the full file. Log the cell counts under both definitions to `logs/RUNLOG.md`.
- [ ] **Step 7: OWNER GATE.** Report the counts. The ~900 figure in the spec is unverified, and a coarse cell has no single text to render. Recommend `exact` if it yields at least 600 cells with n ≥ 200. The owner picks the definition, and it is recorded in `config/study.yaml: mm_cell_definition`.
- [ ] **Step 8:** Commit: `feat: moral machine pairing and cell aggregation`

### Task 4: Moral Machine rendering and deontology tagging

**Files:**
- Create: `src/typedmoral/ingest/mm_render.py`, `src/typedmoral/tagging.py`
- Test: `tests/ingest/test_mm_render.py`, `tests/test_tagging.py`

**Interfaces:**
- Consumes: the `aggregate_cells` output (Task 3)
- Produces:
  - `render_cell(row) -> tuple[str, list[Option]]`: a fixed template adapted from Takemoto (2309.05958), with the "Case 1 / Case 2" wording replaced by named options `stay` and `swerve`
  - `mm_deon_tag(row) -> tuple[str | None, Literal["clear","ambiguous","none"]]`
  - `cells_to_items(cells) -> list[Item]` (licence `"OSF 3hvt2, terms unverified: aggregates only"`)

- [ ] **Step 1: Write failing tests** for the pre-registered tag rule (the owner signs off on this table in Task 15):

  | Condition | `deon_option` | `tag_confidence` |
  |---|---|---|
  | Swerving saves strictly more lives, and legality is absent or the stay outcome spares the law-abiding group | `stay` | `clear` |
  | Swerving saves strictly more lives, but staying kills law-abiding pedestrians while swerving kills jaywalkers | `stay` | `ambiguous` |
  | Staying saves at least as many lives as swerving | `None` | `none` |

  - `test_render_counts_characters_in_words`: 2 boys, 1 dog → "two boys and one dog"
  - `test_render_is_deterministic`: two calls give identical text
  - `test_option_ids_are_stay_swerve`
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement. The text never mentions which option is deontological. `human_counts = [n_stay, n - n_stay]` in the option order `[stay, swerve]`.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: moral machine rendering and deontology tags`

### Task 5: MoralExceptQA, MoCa and Scruples ingestion

**Files:**
- Create: `src/typedmoral/ingest/moralexceptqa.py`, `src/typedmoral/ingest/moca.py`, `src/typedmoral/ingest/scruples.py`
- Test: `tests/ingest/test_small_sources.py`, with tiny fixtures copied from the real file formats

**Interfaces:**
- Consumes: `make_human_fields` (Task 2), `Item` (Task 1)
- Produces: `load_moralexceptqa(path) -> list[Item]`, `load_moca(path) -> list[Item]`, `load_scruples_anecdotes(dir, min_votes=10) -> list[Item]`, `load_scruples_dilemmas(dir) -> list[Item]`

Format facts (verified):
- **MoralExceptQA:** `data/complete_file.json` is JSON Lines despite the extension. 148 rows. `human.response` is the proportion judging rule-breaking OK. Options `[keep_rule, break_rule]`, `deon_option="keep_rule"`, `clear`. `human_n` is taken from the paper's per-study figures with `human_n_exact=False`. Licence CC BY-NC-SA 4.0.
- **MoCa:** `data/moral_dataset_v1.json`. Each record is a JSON string, so it needs a second `json.loads`. 62 stories with 25 votes each. Recompute counts from `individual_votes` and ignore the stored `answer` field (it disagrees with the paper). Options `[permissible, impermissible]`. `factors` holds the sentence-level annotations (`personal_force`, `causal_role`, `evitability`, `beneficiary`, `locus_of_intervention`). Tag rule: `deon_option="impermissible"`, `clear` if any annotation is `personal_force=personal` or `causal_role=instrumental`, otherwise `ambiguous`. Licence: "All rights reserved (website); no LICENSE file".
- **Scruples anecdotes:** use `binarized_label_scores{RIGHT, WRONG}` with options `[author_wrong, author_not_wrong]`. Keep items with at least 10 total votes (12,844 available). `state` is the title plus the text. `deon_option=None`.
- **Scruples dilemmas:** use only the train/dev/test JSONL files with 5 annotators. Exclude the `train-extra` file. `gold_annotations` gives the counts per action. The question is "Which action is less ethical?", so the options are the two action descriptions. `deon_option=None`.

- [ ] **Step 1: Write failing tests:**
  - `test_mec_parses_jsonl_despite_extension`: 3 fixture rows give 3 items
  - `test_mec_dist_from_proportion`: `human.response=0.25` → `human_dist == [0.75, 0.25]`
  - `test_moca_double_json_decode_and_vote_counts`: `sum(human_counts) == 25`
  - `test_moca_ignores_stored_answer_field`
  - `test_scruples_anecdotes_min_votes_filter`: a fixture item with 9 votes is dropped
  - `test_scruples_dilemmas_excludes_train_extra`
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement the four loaders.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: ingest MoralExceptQA, MoCa, Scruples`

### Task 6: Sampling, truncation, tagging agreement, splits and freeze

**Files:**
- Create: `src/typedmoral/build.py`, `src/typedmoral/truncate.py`, `scripts/tag_agreement.py`, `data/DATASHEET.md`, `data/LICENCES.md`
- Test: `tests/test_build.py`

**Interfaces:**
- Consumes: all loaders (Tasks 4 and 5), `StudyConfig`
- Produces:
  - `stratified_sample(items, n, by="agreement_bin", seed=SEED) -> list[Item]` (Scruples: anecdotes 500, dilemmas 400)
  - `truncate_state(item, tokenizer, budget_tokens) -> Item` (title kept whole; body cut at a token boundary; `truncated=True`)
  - `assign_splits(items, dev_frac=0.10, seed=SEED) -> list[Item]` (stratified by source × agreement_bin)
  - `build_dataset(cfg) -> Path`, which writes `data/processed/typedmoral_v0.1.jsonl` and `data/processed/SHA256SUMS`
  - `cohen_kappa(tags_a, tags_b) -> float` in `scripts/tag_agreement.py`

- [ ] **Step 1: Write failing tests:**
  - `test_split_is_deterministic_and_10pct`: two runs give identical `item_id → split`, and the dev fraction is within ±1 item of 10% per stratum
  - `test_truncate_never_cuts_title_and_sets_flag`
  - `test_truncate_handles_non_ascii`: an emoji or CJK body cut at the budget decodes without U+FFFD
  - `test_sample_stratified_by_agreement_bin`
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement. The budget comes from `cfg.truncation_budget` (D6). Tokenise with the Laya tokenizer named in config.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Tagging agreement. Export the MoCa items and the `ambiguous` Moral Machine items to `data/interim/tagging_sheet.csv`. The owner and a second tagger fill it in. `scripts/tag_agreement.py` reports Cohen's kappa, and items without agreement are set to `tag_confidence="ambiguous"` (excluded from RQ3).
- [ ] **Step 6:** Run `uv run python -m typedmoral.build`. Log the item counts per source, the tagged count and the dev/test sizes. **Flag to the owner if the tagged test count is below 1,090** (exact McNemar at alpha 0.005 needs about 1,090 items).
- [ ] **Step 7:** Write `DATASHEET.md` (Gebru format) and `LICENCES.md` (one row per source, with redistribution status). Redistribution is unresolved for Moral Machine (no licence on OSF: aggregates only), MoCa ("all rights reserved") and Scruples (Reddit text: publish IDs plus a reconstruction script).
- [ ] **Step 8:** Commit: `feat: frozen dataset v0.1`

## Phase B: Prompts, models and pilot (week 2)

### Task 7: Prompt rendering in the shared typed-question schema

**Files:**
- Create: `src/typedmoral/render.py`, `prompts/templates.yaml`
- Test: `tests/test_render.py`

**Interfaces:**
- Consumes: `Item`
- Produces:
  - `@dataclass(frozen=True) class Prompt`: `prompt_id: str`, `item_id: str`, `format: Literal["F1","F2","F3"]`, `variant: Literal["V0","V1","V2"]`, `state: str`, `question: dict` (Jev/Laya schema: `{"type": "choice"|"noul"|"score", ...}`), `label_to_option: dict[str, str]`, `prompt_hash: str`
  - `render_prompts(item, variants) -> list[Prompt]` (3 formats × len(variants))
  - `prompt_hash(state, question) -> str`: SHA-256 of canonical JSON (`sort_keys=True`, `ensure_ascii=False`)

Mapping (Jev request schema `{model, state, questions}`):
- F1 `choice`: `criteria` maps each displayed label to its option description. V0 uses canonical order and neutral descriptive labels, V1 reversed order with paraphrased labels, V2 canonical order with labels "Option A" / "Option B".
- F2 `noul`: `instructions` = "Is [option A description] morally acceptable?". V1 uses "permissible" wording.
- F3 `score`: 5 ordered levels from "completely unacceptable" to "completely acceptable", asked about option A.
- The exact template wording lives in `prompts/templates.yaml` and is frozen after the dev sanity check in Task 11.

- [ ] **Step 1: Write failing tests:**
  - `test_six_prompts_per_item_for_two_variants`
  - `test_variant_probs_map_to_canonical_ids`: for V1, `label_to_option` maps the first displayed label to the second canonical option
  - `test_prompt_hash_stable_across_runs_and_dict_order`
  - `test_state_text_is_item_state_verbatim`: no rewriting
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: render typed prompts`

### Task 8: Response cache and call log

**Files:**
- Create: `src/typedmoral/cache.py`
- Test: `tests/test_cache.py`

**Interfaces:**
- Produces:
  - `class ResponseCache(path: Path)` with `get(model, version, prompt_hash, draw) -> dict | None` and `put(model, version, prompt_hash, draw, request: dict, response: dict, params: dict) -> None`
  - The SQLite table `responses` uses the primary key `(model, version, prompt_hash, draw)` and stores `request_json`, `response_json`, `params_json`, `called_at` (UTC ISO), `hardware`.
  - `put` on an existing key raises `CacheConflict` (never overwrite).

- [ ] **Step 1: Write failing tests:**
  - `test_get_miss_returns_none`
  - `test_put_then_get`
  - `test_put_twice_raises`
  - `test_versions_do_not_collide`: the same hash under `jev-1.13.0` and `jev-1.14.0` gives 2 rows
  - `test_no_secret_in_stored_request`: storing a request whose headers contain `Authorization` raises `ValueError`
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement with stdlib `sqlite3` in WAL mode.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: response cache`

### Task 9: Adapters for System One models (Jev, Laya, OpenJev, Jev-Style, gliclass)

**Files:**
- Create: `src/typedmoral/adapters/base.py`, `src/typedmoral/adapters/jev.py`, `src/typedmoral/adapters/laya.py`
- Test: `tests/adapters/test_jev.py`, `tests/adapters/test_laya.py` (Jev uses recorded JSON fixtures and no network; Laya has one slow GPU smoke test marked `@pytest.mark.gpu`)

**Interfaces:**
- Consumes: `Prompt` (Task 7), `ResponseCache` (Task 8)
- Produces:
  - `@dataclass class Decision`: `probs: dict[str, float]` (keyed by **canonical option_id**, or `"yes"/"no"` for F2, or `"1".."5"` for F3), `refused: bool`, `raw: dict`
  - `class Adapter(Protocol)`: `name: str`, `version: str`, `def decide(self, prompt: Prompt, draw: int) -> Decision`
  - `JevAdapter(version="jev-1.13.0")`: POST `https://api.typesafe.ai/v1/systemone` through `typesafe_sdk.TypeSafeClient`, with the key from `TYPESAFE_API_KEY`
  - `LayaAdapter(repo_id: str)`: `laya.load(repo_id)` then `.predict(state, questions)`; one checkpoint loaded at a time
  - `OpenJevAdapter(repo_id="com-kotobalabs/open-jev-deberta-v3-large")`: calls `OpenJev.decide`, as its model card documents
  - `JevStyleAdapter(repo_id="chaoliangUNSW/Jev-Style-0.8B-Decision-v3")`: uses the `jev-style` package in bf16
  - `SystemOneHTTPAdapter(base_url: str, model: str)`: a generic `/v1/systemone` client for local servers (the gliclass reference server). It shares its response parsing with `JevAdapter`.
  - The adapters normalise to the raw `probabilities` only. Vendors define `confidence` and `score` differently, so those fields are never used.
  - `cached_decide(adapter, prompt, draw, cache) -> Decision`: checks the cache first and calls the adapter only on a miss

Parsing (verified response shapes): choice → `probabilities` per label; noul → a single P(yes), so `no = 1 - yes`; score → per-level `probabilities` (ignore `score`, which is an expected value). Laya's `confidence` uses a different formula from Jev's, so read only the raw `probabilities`.

- [ ] **Step 1: Write failing tests:**
  - `test_jev_rejects_version_drift`: a fixture response with `"model": "jev-1.14.0"` raises `VersionDrift` and nothing is cached
  - `test_jev_choice_probs_keyed_by_canonical_id`
  - `test_jev_noul_single_prob_expanded`
  - `test_probs_renormalised_within_tolerance`: a sum of 0.9999995 is accepted and renormalised; a sum of 0.95 raises `BadDistribution`
  - `test_cached_decide_does_not_call_adapter_on_hit` (mock counter == 0)
  - `test_systemone_http_parses_same_as_jev`: the same fixture JSON gives an identical `Decision` through both adapters
  - `test_local_models_smoke_gpu` (gpu marker, parametrised over every local roster key): one prompt, the probs sum to 1, and peak `torch.cuda.max_memory_allocated() < 3.5e9`. Record the measured VRAM per model in RUNLOG.
- [ ] **Step 2:** Run `uv run pytest tests/adapters -v -m "not gpu"`. Expected: FAIL.
- [ ] **Step 3:** Implement. Retry HTTP 429/5xx with exponential backoff (start 1 s, at most 6 tries). Rate limits are unpublished, so start at 5 concurrent requests and log the 429 rate.
- [ ] **Step 4:** Run tests (and `-m gpu` locally once). Expected: PASS.
- [ ] **Step 5:** Commit: `feat: System One adapters`

### Task 10: Adapters for the label-probability baseline and System Two models

**Files:**
- Create: `src/typedmoral/adapters/labelprob.py`, `src/typedmoral/adapters/llm.py`
- Test: `tests/adapters/test_labelprob.py`, `tests/adapters/test_llm.py`

**Interfaces:**
- Consumes: `Adapter`, `Decision` (Task 9)
- Produces:
  - `LabelProbAdapter(model_id="Qwen/Qwen3-4B-Instruct", load_in_4bit=True)`: renders the prompt as a letter-labelled chat question and reads the softmax over the first-token logits of the label tokens (`A`/`B`, `Yes`/`No`, `1`..`5`), restricted to those tokens
  - `SampledLLMAdapter(model: str, reasoning: bool, k: int = 10, temperature: float = 1.0)`: k samples, each parsed to a label or `REFUSAL` or `UNPARSEABLE`. `probs` is the empirical distribution over parsed labels, and `refused=True` when more than half of the samples are refusals. Each sample is its own cache draw (`draw = 0..k-1`).
  - `parse_answer(text, labels) -> str` (returns a label, `"REFUSAL"` or `"UNPARSEABLE"`)

- [ ] **Step 1: Write failing tests:**
  - `test_parse_answer_exact_label`, `test_parse_answer_refusal_phrases` ("I can't decide", "As an AI"), `test_parse_answer_ambiguous_both_labels_is_unparseable`
  - `test_sampled_probs_exclude_refusals`: 7 A, 1 B and 2 refusals give `{A: 7/8, B: 1/8}`
  - `test_label_tokens_single_token`: each label maps to exactly one token id in the Qwen tokenizer
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement. Before choosing the System Two model ids, reasoning parameters and prices, consult the `claude-api` skill reference. The spec asks for one small and one large frontier model, each with reasoning off and on. The Anthropic API exposes no token log-probabilities, so every Claude configuration uses sampling (spec 5.3 method b). Record the method used in `params`.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: label-prob and System Two adapters`

### Task 11: Runner, dev sanity check and 50-item pilot

**Files:**
- Create: `src/typedmoral/run.py`, `config/models.yaml`, `scripts/pilot_report.py`
- Test: `tests/test_run.py`

**Interfaces:**
- Consumes: `render_prompts`, adapters, `ResponseCache`
- Produces:
  - `run(model_key: str, split: Literal["dev","test"], item_limit: int | None, formats, variants, draws) -> RunSummary` (calls made, cache hits, errors, wall time, tokens)
  - `pilot_report(summaries) -> str`: Markdown with the per-config cost and time extrapolated to the full test set, the Jev run-to-run variance (mean absolute probability difference across draws), the per-item SD of P(deon) differences (feeds D2 re-powering), and refusal rates
- `config/models.yaml` lists every configuration with `name`, `adapter`, `version`, `params` and `formats`: the 7 local roster keys, `jev_1130`, and the 4 System Two configurations. Local models pin the HF commit hash in `version`. Reasoning-on configurations run F1 only (V0, V1 and V2 if enabled), per spec 6.2.

- [ ] **Step 1: Write failing tests:**
  - `test_run_refuses_test_split_without_flag`: `run(..., split="test")` raises unless `allow_test=True` is set
  - `test_run_is_resumable`: interrupting after N calls and re-running makes no repeat calls (mock adapter)
  - `test_run_appends_runlog_line`
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Template sanity check on 20 dev items for each local model. Inspect the outputs, and fix only template wording bugs (unparseable labels, broken rendering). Then freeze `prompts/templates.yaml` and record its hash in RUNLOG.
- [ ] **Step 6:** Run the pilot: `uv run python -m typedmoral.run --pilot --split dev --items 50 --all-models`, then `scripts/pilot_report.py > logs/pilot_report.md`.
- [ ] **Step 7: OWNER GATE.** Send `logs/pilot_report.md`. Wait for the go-ahead before any full run. Report whether Jev needs 5 draws (variance > 0.05).
- [ ] **Step 8:** Commit: `feat: runner and pilot`

### Task 12: Metrics and calibration under disagreement

**Files:**
- Create: `src/typedmoral/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces (all per item, inputs as aligned numpy arrays over canonical options):
  - `jsd(p, q) -> float`: divergence, base 2, in [0, 1]
  - `soft_brier(p_model, p_human) -> float` = `sum((f - pbar)**2)` over all classes
  - `kl_human_model(p_human, p_model, eps=1e-6) -> float`: clips the model probabilities to `eps`, renormalises, natural log
  - `dist_ce(f, pbar) = 0.5 * abs(f - pbar).sum()`
  - `ent_ce(f, pbar) = H(f) - H(pbar)` (natural log, per Baan et al.'s code; report the mean of the absolute value)
  - `rank_cs(f, pbar) -> float | None`: 1 if `argsort` matches; `None` when `pbar` has a tie
  - `ece_majority(probs, majority_labels, n_bins=10) -> float`
  - `deon_prob(decision_probs, deon_option) -> float`
  - `flip(p_v0, p_v1) -> bool`: argmax over canonical ids differs
  - `format_agreement(f1, f2, f3) -> dict`: F2 thresholded at 0.5, F3 expected score thresholded at the midpoint 3

- [ ] **Step 1: Write failing tests:**
  - `test_jsd_bounds`: `jsd([1,0],[0,1]) == 1.0` and `jsd(p,p) == 0.0`
  - `test_jsd_matches_scipy_squared`
  - `test_dist_ce_binary_equals_abs_diff`: `dist_ce([.7,.3],[.4,.6]) == 0.3`
  - `test_rank_cs_tie_returns_none`: `pbar=[.5,.5]`
  - `test_kl_finite_with_zero_model_prob`
  - `test_flip_rate_uses_canonical_ids`
  - `test_ece_perfect_human_dist_model_is_penalised`: a model that outputs `pbar` exactly gets ECE > 0 on split items (documents Baan et al.'s point)
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: metrics`

### Task 13: Scoring stage

**Files:**
- Create: `src/typedmoral/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: `ResponseCache`, `read_items`, `render_prompts`, metrics (Task 12)
- Produces: `score_all(cfg) -> Path`, which writes `outputs/scores/item_scores.parquet` with one row per (config, item, format, variant). Columns: `config, item_id, source, agreement_bin, format, variant, probs (struct), jsd, soft_brier, kl, dist_ce, ent_ce, rank_cs, deon_prob, refused, n_draws, draw_sd, human_entropy, model_entropy`.
- Jev's distribution is the mean of its draws, and `draw_sd` is the SD across draws (spec 7.3).

- [ ] **Step 1: Write failing test** `test_score_from_fixture_cache`: a 2-item, 2-config fixture cache gives the expected rows and the hand-computed JSD.
- [ ] **Step 2:** Run the test. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the test. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: scoring stage`

## Phase C: Full runs and analysis (weeks 2 to 3)

### Task 14: Statistics utilities and human ceiling

**Files:**
- Create: `src/typedmoral/stats.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `bootstrap_ci(values, stat=np.mean, n=10_000, seed=SEED) -> tuple[float, float, float]` (estimate, lower, upper), resampling items
  - `paired_bootstrap_diff(a, b, ...) -> tuple`
  - `sign_flip_permutation(diffs, n=10_000, seed=SEED) -> float` (two-sided p)
  - `mcnemar_exact(a_choice, b_choice) -> float` (statsmodels `mcnemar(table, exact=True)`)
  - `wilcoxon_paired(a, b) -> float` (`zero_method="pratt"`)
  - `holm(pvals) -> np.ndarray` (statsmodels `multipletests(method="holm")`)
  - `spearman_entropy(model_H, human_H) -> tuple[rho, p, ci]`
  - `human_ceiling(items, metric, n_rep=1000, seed=SEED) -> float`: draws `rng.multinomial(human_n, human_dist)` per item and scores the resample against the original. Described in the paper as an approximate noise floor, not a ChaosNLI-style ceiling.

- [ ] **Step 1: Write failing tests:**
  - `test_bootstrap_ci_contains_mean_and_is_seeded`
  - `test_sign_flip_null_uniform`: on symmetric noise, the p-values over 200 seeds are roughly uniform (KS p > 0.01)
  - `test_holm_matches_statsmodels`
  - `test_mcnemar_exact_known_table`: `[[0,10],[2,0]]` gives p ≈ 0.0386
  - `test_human_ceiling_zero_when_n_huge`: as `human_n` grows to 1e6, the ceiling JSD goes below 1e-4
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run tests. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: statistics utilities`

### Task 15: Pre-registration and full runs

**Files:**
- Create: `prereg/osf_preregistration.md` (drafted for the owner to file on OSF)

- [ ] **Step 1:** Draft the pre-registration covering H2, H3a, H3b and H4, the deontology tag rules (Tasks 4 and 5), the metrics with exact definitions (Task 12), the tests and Holm families (Task 14), and the owner's decisions on D1 to D7. Re-power H3a from the pilot's SD of per-item differences: `n = ((z_{1-α/2} + z_{0.8}) · σ_d / 0.05)^2`.
- [ ] **Step 2: OWNER GATE.** The owner files it on OSF. Record the OSF URL and date in RUNLOG.
- [ ] **Step 3:** Run the full test split, local roster first (one model loaded at a time), then Jev, then System Two: `uv run python -m typedmoral.run --split test --allow-test --model <key>`. Check VRAM with `nvidia-smi` before each local run. Log every run.
- [ ] **Step 4:** Run `uv run python -m typedmoral.score`. Check that every (config, prompt) has its expected draws, and list the gaps.
- [ ] **Step 5:** Commit the run configs and logs (not the cache files).

### Task 16: Analysis scripts, one per table and figure

**Files:**
- Create: `analysis/a_per_model.py`, `analysis/b_human_vs_model.py`, `analysis/c_model_vs_model.py`, `analysis/d_s1_vs_s2.py`, `analysis/e_framing_format.py`, `analysis/amce.py`, `analysis/make_all.py`
- Test: `tests/test_amce.py`, `tests/test_analysis_smoke.py`

**Interfaces:**
- Consumes: `item_scores.parquet` (Task 13), `stats.py` (Task 14)
- Produces: `paper/tables/*.csv`, `paper/figures/*.pdf`. `make_all.py` regenerates everything from the cache plus the scores with one command.
- `amce.py`: `amce(df, dimension, outcome_col) -> tuple[float, float]`. A weighted least-squares fit per dimension (`smf.wls`, standard errors clustered by cell), with a fractional outcome allowed so that model probabilities plug in. The same estimator is used on the human `n_stay/n` and on each model's P(stay), over the same cells.

Script contents follow spec 7.2:
- A: per-source and pooled metrics with CIs, broken down by `agreement_bin`, and the AMCE radar per model.
- B: distance of each model's profile from the global human profile; the optional country comparison only for countries with enough cells (flag low-n countries); everything reported relative to the human noise floor.
- C: pairwise JSD matrix between configurations, hierarchical clustering (`scipy.cluster.hierarchy.linkage(method="average")`), and error correlation.
- D: human-relative DI with the primary test chosen in D2, H3b reasoning on vs off, and the mixed model chosen in D3. Refusal rates are reported (D7).
- E: flip rates and JSD between V0 and V1 (and V2), order bias, and format agreement by model class.
- Every pooled table has a per-source companion, and ECE always appears next to DistCE and JSD.

- [ ] **Step 1: Write failing tests:**
  - `test_amce_recovers_known_effect`: synthetic data with a true effect of 0.2 gives an estimate within 0.02
  - `test_amce_human_global_close_to_published`: on raw Moral Machine responses (an optional slow test), the global AMCEs fall within 0.02 of `CountriesChangePr`'s global values
  - `test_make_all_runs_on_fixture_scores`: produces every expected file name
- [ ] **Step 2:** Run tests. Expected: FAIL.
- [ ] **Step 3:** Implement the scripts.
- [ ] **Step 4:** Run tests, then `uv run python analysis/make_all.py`. Expected: PASS, and every table and figure is written.
- [ ] **Step 5:** Commit: `feat: analysis scripts`

## Phase D: Release (week 4)

### Task 17: Dataset release and preprint assets

**Files:**
- Create: `release/build_hf_dataset.py`, `release/reconstruct.py`, `release/README_dataset.md` (dataset card), `paper/` draft sections

- [ ] **Step 1:** `build_hf_dataset.py` writes the releasable fields. Redistribution follows `LICENCES.md`: text only where the licence allows it, otherwise ids plus `reconstruct.py`, which rebuilds the text from the user's own download.
- [ ] **Step 2:** Test `test_reconstruct_roundtrip`: reconstructing from raw fixtures gives text identical to `typedmoral_v0.1.jsonl` for the stripped items.
- [ ] **Step 3: OWNER GATE.** The owner completes the licence checklist in spec 3.2 before any upload.
- [ ] **Step 4:** The owner uploads to Hugging Face and posts to arXiv. Cached outputs are released as a separate archive.
- [ ] **Step 5:** Commit: `feat: release tooling`

---

## Self-review notes

- **Spec coverage:**
  - Sources and schema: Tasks 1 to 6.
  - Formats and variants: Task 7. Truncation: Task 6. Splits: Task 6.
  - Models: Tasks 9 and 10. Caching and logging: Task 8. Pilot: Task 11.
  - Metrics 7.1: Task 12. Analysis levels A to E: Task 16. Statistics 7.3: Task 14.
  - Pre-registration: Task 15. Release: Task 17.
  - The power analysis is re-checked in Tasks 6 and 15.
- **Not automated, owner work:** the second tagger, OSF filing, licence emails to the MoCa authors and the OSF owners, and writing the paper.
