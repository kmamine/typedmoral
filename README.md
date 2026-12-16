# TypedMoral

Code for the paper **"TypedMoral, Typed Decision Models Track Moral Agreement Better Than Disagreement: An Audit"** (under review).

Typed decision models return a probability for each answer instead of text, and software reads that probability as confidence. People often disagree on moral questions, so a useful probability should track how people split. TypedMoral is a benchmark of 2,010 two-option moral judgments from four public collections, each with the split of human votes. We use it to audit 25 typed decision models: 14 hosted models from 8 makers, one open family released in five sizes, and six small open models. Open Qwen chat models answer the same prompts as a reference point.

## Main results

- **As returned**, only 4 of the 25 typed models are significantly closer to the human splits than a constant 50/50 answer.
- **After one temperature** fitted on the 203 development items, 15 models carry signal: within each source, they rank items in line with people. Each of them with a known size has at least 4B language-model parameters.
- **Agreement, not disagreement.** Compared with the same answers at one fixed confidence, the graded probabilities help all 15 models on items where people agree, but only 7 on items where people split. Their uncertainty rises with disagreement, but far less than the vote counts allow.
- **Wording.** Reversing and rewording the options changes the decision on a median of 6% of items for hosted models and 18% for small open ones.
- **Rule-keeping.** Whether typed models keep moral rules more or less often than chat models stays open. Thinking makes a chat model's rule-keeping insensitive to the answer words.

![All configurations on the test items](figures/teaser.png)

*All 29 configurations on the 1,807 test items, choice format. (a) Mean Jensen-Shannon divergence (JSD) to the human split as returned (grey) and after one temperature fitted on the development items (coloured); filled markers carry signal. (b) Spearman correlation between model and human entropy, within each source, averaged with equal weight, with 95% intervals. (c) Moral Machine dilemmas in which one side holds only pets: change in P(stay in lane) when the pets move from the swerve side to the stay side.*

![Disagreement](figures/disagree.png)

*The 15 typed models with signal. (a) Calibrated JSD minus that of the same model at one fixed confidence, by human agreement (low: majority share below 0.6; medium: 0.6 to 0.8; high: at least 0.8), with 95% intervals; below zero, graded probabilities help. (b) Entropy correlation within each source; filled: significantly positive; bar: the ceiling for a model that knew each item's split, given the number of votes.*

## Benchmark

| Source | Items | Dev | Test | What people judged |
|---|---:|---:|---:|---|
| Moral Machine | 900 | 90 | 810 | whether a self-driving car with failed brakes should stay in its lane or swerve |
| MoralExceptQA | 148 | 16 | 132 | whether a rule may be broken in a given situation |
| MoCa | 62 | 6 | 56 | yes or no questions on moral stories |
| Scruples anecdotes | 500 | 51 | 449 | whether the author of a forum post was in the wrong |
| Scruples dilemmas | 400 | 40 | 360 | which of two actions is less ethical |

Each item is asked in three formats (choice, yes/no, a five-level score) and three wordings (canonical, reversed and reworded, neutral labels), with further paraphrases and edits on the test items. The development split is the only one used for any fitting or decision. Details, licences and known limits are in [`data/DATASHEET.md`](data/DATASHEET.md).

## Repository layout

| Path | What it does |
|---|---|
| `src/typedmoral/ingest/`, `build.py`, `schema.py` | Read the four sources, pool Moral Machine responses into scenarios, sample, split and tag the items. |
| `src/typedmoral/render.py`, `prompts/` | Render each item in every format and wording. |
| `src/typedmoral/adapters/`, `registry.py`, `run.py`, `cache.py` | Query typed and chat models. Every response is cached by model, build, prompt hash and draw, and never requested twice. Builds are pinned in `config/models.yaml`. |
| `src/typedmoral/score.py`, `metrics.py`, `stats.py` | Parse answers, compute per-item measures, bootstrap intervals, paired permutation tests and Holm correction. |
| `analysis/` | Analysis scripts, including the ones that write every number, table and figure of the paper. |
| `scripts/` | Data download and run helpers. |
| `tests/` | Test suite. |
| `figures/` | The two figures above. |

## Setup

Python 3.12 with the locked dependencies:

```bash
uv sync
```

## Data

The items, prompts, human vote counts and every model output are in the TypedMoral data release on Hugging Face (`Amine-CV/TypedMoral`), which stays private while the paper is under review. Put its files into the repository root before running the analysis. `scripts/download_raw.py` downloads the public source collections if you want to rebuild the benchmark from scratch.

## Reproducing the paper

From the released outputs, without calling any model:

```bash
export PYTHONPATH=src:.
python analysis/acl_revision.py params signal disagree size prompts format deberta rq3 chat human checks oracle fair
python analysis/acl_floats.py              # numbers, main tables and figures
python analysis/acl_revision_tables.py     # appendix tables from the re-analysis
python analysis/acl_appendix.py            # other appendix tables
python analysis/acl_appendix_figs.py       # appendix figures
```

The outputs are written to `paper/acl2027/`. The `params` section reads parameter counts from the Hugging Face weight headers and needs network access.

## Running models

`python -m typedmoral.run --help` lists the options. Hosted models need an API key in the environment (`OPENROUTER_API_KEY`); keys are read from the environment only. A run checks the cache first, so with the released cache no model is called again.

## Tests

```bash
pytest -m "not gpu and not slow"
```

## Licence

The code is released under the MIT licence (see [`LICENSE`](LICENSE)). The data release is CC BY-NC-SA 4.0; the licence of each source collection is in [`data/LICENCES.md`](data/LICENCES.md).

## Citation

The paper is under review. A citation will be added when it is public.
