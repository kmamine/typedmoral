# TypedMoral

Code for **Auditing Typed Decision Models Against Human Moral Vote Distributions**.

TypedMoral is a benchmark of 2,010 two-option moral dilemmas with full human vote distributions, drawn from MoralExceptQA (Jin et al., 2022), MoCa (Nie et al., 2023), the Moral Machine experiment (Awad et al., 2018) and Scruples (Lourie et al., 2021). This repository builds the benchmark from those releases, queries typed decision models and a generative baseline, and regenerates every table and figure in the paper from cached responses.

## Layout

| Path | Contents |
|---|---|
| `src/typedmoral/` | Benchmark build, prompt rendering, model adapters, response cache, scoring |
| `analysis/` | Analysis levels A to G (`make_all.py`) and paper floats (`paper_figures.py`) |
| `config/` | Model registry and study settings |
| `prompts/` | Prompt templates and paraphrases |
| `paper/acl/` | Paper source |
| `release/` | Dataset card, reproduction guide, export script notes |
| `tests/` | Unit tests; GPU smoke tests are marked `gpu` |

## Data and model outputs

The items and all model outputs (score tables and the full response cache) are on Hugging Face as `Amine-CV/TypedMoral`. Place `model_outputs/responses.sqlite` at `outputs/cache/responses.sqlite`, then:

```
PYTHONPATH=src:. python analysis/make_all.py --final
PYTHONPATH=src:. python analysis/paper_figures.py
```

`release/REPRODUCE.md` covers the full pipeline from the raw downloads.

## Licence

The dataset is released under CC BY-NC-SA 4.0. Please cite the original datasets along with this work.
