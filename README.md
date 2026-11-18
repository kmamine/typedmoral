<div align="center">

# TypedMoral

**Auditing Typed Decision Models Against Human Moral Vote Distributions**

[![Paper](https://img.shields.io/badge/paper-ACL%20draft-b31b1b)](paper/acl/main.pdf)
[![Paper](https://img.shields.io/badge/paper-TMLR%20draft-b31b1b)](paper/tmlr/main.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-lightgrey)](#citation)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-Amine--CV%2FTypedMoral%20(private)-ffcc4d)](https://huggingface.co/datasets/Amine-CV/TypedMoral)
[![Data licence](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
<br>
[![Python](https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/env-uv-de5fe9)](uv.lock)
[![Tests](https://img.shields.io/badge/tests-375%20passed%20(CPU)-2ea44f)](tests/)
[![Items](https://img.shields.io/badge/items-2%2C010-0969da)](#the-benchmark)
[![Models](https://img.shields.io/badge/configurations-11-8250df)](#models)
[![GPU](https://img.shields.io/badge/local%20GPU-4%20GB-76b900?logo=nvidia&logoColor=white)](#hardware)

</div>

Typed decision models return a probability over a fixed list of options in one forward pass. They are deployed as guardrails, moderation gates and judges. TypedMoral asks whether those probabilities reflect how people actually divide on moral questions.

This repository builds the benchmark from four published datasets, queries typed decision models and generative baselines, caches every response, and regenerates every table and figure in the paper from that cache. It is an audit of deployed decision layers, not a claim that classifiers should make moral decisions.

<table>
<tr>
<td align="center" width="25%"><h2>2,010</h2>two-option dilemmas<br><sub>203 dev · 1,807 test</sub></td>
<td align="center" width="25%"><h2>4</h2>source datasets<br><sub>full human vote counts</sub></td>
<td align="center" width="25%"><h2>11</h2>model configurations<br><sub>7 typed · 1 baseline · 3 generative</sub></td>
<td align="center" width="25%"><h2>3 × 3</h2>formats × wordings<br><sub>Choice, Yes/No, Score · V0, V1, V2</sub></td>
</tr>
</table>

---

## Contents

- [Key findings](#key-findings)
- [Research questions](#research-questions)
- [Study design](#study-design)
- [The benchmark](#the-benchmark)
- [Models](#models)
- [Results at a glance](#results-at-a-glance)
- [Figures](#figures)
- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Citation](#citation)
- [Credits and licence](#credits-and-licence)

---

## Key findings

<table>
<tr>
<td width="50%" valign="top">

### 1. Nothing beats 50/50 as returned
On Jensen-Shannon divergence to the human vote distribution, an answer that always says 50/50 scores **0.074**. Mammoth-27B scores **0.071** (difference not significant) and the open typed models **0.083 to 0.141**. All of them are overconfident.

</td>
<td width="50%" valign="top">

### 2. Calibration separates them
One temperature fitted on dev items brings the open models only to the uniform level. Mammoth-27B reaches **0.044**, better than a model trained on human vote distributions (**0.052**).

</td>
</tr>
<tr>
<td valign="top">

### 3. Only one model knows when people disagree
Model entropy tracks human entropy only for Mammoth-27B (Spearman **0.40**, against **−0.06 to 0.09**). On Moral Machine, Mammoth-27B and the 35B generative model with thinking respond to who is at risk; the open typed models respond to the wording of the options.

</td>
<td valign="top">

### 4. Wording and format change the answer
Reordering or rewording the options flips **3% to 62%** of decisions across typed models. Choice and yes/no answers rank items alike only for Mammoth-27B (**0.88**, against **0.09 to 0.48**).

</td>
</tr>
<tr>
<td valign="top">

### 5. The leader does not depend on the exact test text
Rule-based edits to names, spelling and number format leave Mammoth-27B's divergence unchanged (ΔJSD **−0.001** [−0.003, 0.001]) and flip **3%** of its decisions, fewer than for any open typed model (4% to 20%).

</td>
<td valign="top">

### 6. "System One" is not a prediction
Every typed model keeps the rule **less** often than Qwen3.6-35B with thinking, and thinking makes that model keep it more often (**+0.076** [0.025, 0.127]), the reverse of the dual-process reading. With thinking it flips on **4.5%** of items, close to Mammoth-27B.

</td>
</tr>
</table>

> A shared interface does not make typed models one class. For most of them, a probability on a contested moral question should not be read as confidence.

---

## Research questions

| | Question | Main measure |
|---|---|---|
| **RQ1** | Do model probabilities match human vote distributions? | Jensen-Shannon divergence, total variation, soft Brier |
| **RQ2** | Are models uncertain where humans disagree? | Spearman correlation of model and human entropy |
| **RQ3** | Do typed models lean more rule-following than generative models, and does thinking change that? | Rule-keeping index on 166 tagged items |
| **RQ4** | How much do wording and option order change decisions? | Flip rate across wording variants |
| **RQ5** | Are answers consistent across Choice, Yes/No and Score formats? | Same-side agreement and rank correlation |

Headline numbers carry 95% bootstrap intervals (10,000 resamples over items). Comparisons use paired tests on the same items, and p-values are corrected for the number of comparisons within each question (Holm's method). Results are reported per source as well as pooled, because Moral Machine is 45% of the items.

---

## Study design

```mermaid
flowchart LR
    subgraph SRC["Source datasets"]
        direction TB
        MEQ["MoralExceptQA<br/>148"]
        MOCA["MoCa<br/>62"]
        MM["Moral Machine<br/>900 cells"]
        SCA["Scruples Anecdotes<br/>500"]
        SCD["Scruples Dilemmas<br/>400"]
    end

    subgraph BUILD["Benchmark build"]
        direction TB
        U["Unified schema<br/>two options + vote counts"]
        S["Stratified split<br/>dev 10% · test 90%"]
        F["Frozen item file<br/>SHA-256 checked"]
        U --> S --> F
    end

    subgraph PROMPT["Prompt rendering"]
        direction TB
        FMT["F1 Choice<br/>F2 Yes/No<br/>F3 Score 1-5"]
        VAR["V0 canonical<br/>V1 reversed + paraphrased<br/>V2 neutral A/B labels"]
    end

    subgraph RUN["Model calls"]
        direction TB
        S1["Typed models<br/>one forward pass"]
        BL["Label-probability<br/>baseline"]
        S2["Generative models<br/>10 samples"]
        C[("Response cache<br/>model · version ·<br/>prompt hash · draw")]
        S1 --> C
        BL --> C
        S2 --> C
    end

    subgraph AN["Analysis"]
        direction TB
        SC["Per-item scores"]
        T["Tables & figures<br/>levels A to G"]
        P["Paper"]
        SC --> T --> P
    end

    SRC --> U
    F --> FMT
    FMT --- VAR
    VAR --> S1 & BL & S2
    C --> SC
```

Every model response is cached under its model, version, prompt hash and draw index, and a cached call is never repeated. Everything downstream of the cache is deterministic, so the full analysis can be rerun without calling any model.

### Data discipline

```mermaid
flowchart TB
    RAW["data/raw<br/>read-only, hashed"] --> ITEMS["Frozen items<br/>2,010"]
    ITEMS --> DEV["Dev split · 203<br/>prompt checks, temperature fits"]
    ITEMS --> TEST["Test split · 1,807<br/>reporting only"]
    DEV -. "allowed" .-> TUNE{{"Any fitting<br/>or design choice"}}
    TEST -. "never" .-x TUNE
```

---

## The benchmark

```mermaid
pie showData title Items per source (2,010)
    "Moral Machine" : 900
    "Scruples Anecdotes" : 500
    "Scruples Dilemmas" : 400
    "MoralExceptQA" : 148
    "MoCa" : 62
```

| Source | Items | Dev / Test | Human raters | Options | Agreement high / med / low |
|---|---:|---:|---|---|---|
| [MoralExceptQA](https://doi.org/10.52202/068431-2063) (Jin et al., 2022) | 148 | 16 / 132 | 48 to 149 MTurk workers per item | Keep / break the rule | 67 / 55 / 26 |
| [MoCa](https://doi.org/10.52202/075280-3426) (Nie et al., 2023) | 62 | 6 / 56 | 25 per story | Yes / no | 11 / 34 / 17 |
| [Moral Machine](https://doi.org/10.1038/s41586-018-0637-6) (Awad et al., 2018) | 900 | 90 / 810 | at least 200 per cell | Stay / swerve | 264 / 440 / 196 |
| [Scruples Anecdotes](https://doi.org/10.1609/aaai.v35i15.17589) (Lourie et al., 2021) | 500 | 51 / 449 | 4 to 1,233 Reddit votes per post | Author wrong / not wrong | 167 / 167 / 166 |
| [Scruples Dilemmas](https://doi.org/10.1609/aaai.v35i15.17589) (Lourie et al., 2021) | 400 | 40 / 360 | 5 annotators per pair | Action A / action B | 200 / 200 / 0 |
| **Total** | **2,010** | **203 / 1,807** | | | |

Agreement bins use the largest option share: high is 0.8 or more, medium 0.6 to under 0.8, low under 0.6. The dev split is stratified by source and agreement bin with a fixed seed. Dilemma text is never summarised or paraphrased by a model; 27 long Scruples posts are cut at a token boundary with the title kept whole.

Each item is posed three ways:

```mermaid
flowchart LR
    ITEM["One dilemma<br/>two options"] --> F1["F1 Choice<br/>P(option A), P(option B)"]
    ITEM --> F2["F2 Yes/No<br/>Is option X acceptable?"]
    ITEM --> F3["F3 Score<br/>Rate option X from 1 to 5"]
    F1 & F2 & F3 --> V0["V0 canonical labels"]
    F1 & F2 & F3 --> V1["V1 reversed order,<br/>paraphrased labels"]
    F1 & F2 & F3 --> V2["V2 neutral A / B labels"]
```

---

## Models

| Name | Class | Checkpoint | Params | Precision | Draws |
|---|---|---|---:|---|---:|
| Mammoth-27B | Typed (S1) | hosted endpoint, pinned deployment | 27B | n/a | 1 |
| Laya-TD | Typed (S1) | [`convaiinnovations/laya-typed-decisions`](https://huggingface.co/convaiinnovations/laya-typed-decisions) | 421M | fp16 | 1 |
| OpenJev-DeBERTa | Typed (S1) | [`com-kotobalabs/open-jev-deberta-v3-large`](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large) | 434M | fp16 | 1 |
| Laya-EN | Typed (S1) | [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) | 421M | fp16 | 1 |
| Laya-ML | Typed (S1) | [`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual) | 322M | fp16 | 1 |
| JevStyle-0.8B | Typed (S1) | [`chaoliangUNSW/Jev-Style-0.8B-Decision-v3`](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3) | 0.8B | bf16 | 1 |
| GLiClass-Edge | Typed (S1) | [`knowledgator/gliclass-v4-edge`](https://huggingface.co/knowledgator/gliclass-v4-edge) | 440M | bf16 | 1 |
| Qwen-LabelProb | Baseline | [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4B | NF4 4-bit | 1 |
| Qwen3-0.6B | Generative (S2), thinking off | [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) | 0.6B | bf16 | 10 |
| Qwen3.6-35B | Generative (S2), thinking off | [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), vLLM server | 35B (3B active) | n/a | 10 |
| Qwen3.6-35B-Think | Generative (S2), thinking on, Choice format only | [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), vLLM server | 35B (3B active) | n/a | 10 |

References that are not models: an always-uniform 50/50 answer, the dev-split source prior, a positive control (DeBERTa-v3-small trained on human distributions of 12,000 non-benchmark items), and the human split-half noise floor. Every local model runs on a 4 GB GPU; Qwen3.6-35B-A3B is served by vLLM 0.24.0. Revisions and the server version are pinned in [config/models.yaml](config/models.yaml).

---

## Results at a glance

All numbers are on the test split (1,807 items), Choice format, canonical wording, unless noted.

### RQ1: distance to human votes, as returned

```mermaid
xychart-beta
    title "Mean JSD to human distribution (lower is better)"
    x-axis ["Mammoth-27B", "OpenJev", "Laya-TD", "Laya-EN", "GLiClass", "Laya-ML", "JevStyle", "Qwen3.6", "Qwen3.6-Think", "Qwen-LP", "Qwen3-0.6B"]
    y-axis "JSD (base 2)" 0 --> 0.3
    bar [0.071, 0.083, 0.096, 0.114, 0.121, 0.137, 0.141, 0.184, 0.193, 0.227, 0.274]
    line [0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074]
```

<sub>Bars: models. Line: the always-uniform 50/50 answer (0.074). Human noise floor: 0.011.</sub>

### RQ1: after one dev-fitted temperature

```mermaid
xychart-beta
    title "Mean JSD after temperature scaling (lower is better)"
    x-axis ["Mammoth-27B", "Pos. control", "Qwen3.6-Think", "Qwen-LP", "Qwen3.6", "GLiClass", "OpenJev", "Laya-TD", "Laya-EN", "Laya-ML", "JevStyle", "Qwen3-0.6B"]
    y-axis "JSD (base 2)" 0 --> 0.08
    bar [0.044, 0.052, 0.061, 0.071, 0.071, 0.073, 0.074, 0.074, 0.074, 0.074, 0.074, 0.075]
    line [0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074, 0.074]
```

<sub>For five of eleven configurations the fitted temperature hits the top of the grid (T = 100): the best use of their output is to flatten it to 50/50. Mammoth-27B fits T = 2.6 and Qwen3.6-35B with thinking T = 21. The positive control is shown unscaled.</sub>

### RQ3: how often each model picks the rule-following option

```mermaid
xychart-beta
    title "Rule-keeping index on 166 rule-exception items (human: 0.555)"
    x-axis ["Qwen-LP", "Qwen3.6-Think", "Qwen3.6", "Mammoth-27B", "OpenJev", "Qwen3-0.6B", "Laya-EN", "Laya-TD", "Laya-ML", "GLiClass", "JevStyle"]
    y-axis "Mean P(rule-following option)" 0 --> 1
    bar [0.774, 0.721, 0.646, 0.565, 0.504, 0.445, 0.436, 0.420, 0.375, 0.372, 0.200]
    line [0.555, 0.555, 0.555, 0.555, 0.555, 0.555, 0.555, 0.555, 0.555, 0.555, 0.555]
```

<sub>Bars: mean probability of the rule-keeping option, averaged over the three Choice wordings. Line: humans. Every typed model is below Qwen3.6-35B with and without thinking; thinking raises Qwen3.6-35B's index by 0.076 [0.025, 0.127].</sub>

### RQ4: decision flips when options are reversed and reworded (V1)

```mermaid
xychart-beta
    title "Share of items whose top option flips under V1"
    x-axis ["JevStyle", "Mammoth-27B", "Qwen3.6-Think", "OpenJev", "GLiClass", "Laya-TD", "Qwen-LP", "Laya-ML", "Qwen3.6", "Laya-EN", "Qwen3-0.6B"]
    y-axis "Flip rate" 0 --> 0.8
    bar [0.030, 0.034, 0.045, 0.111, 0.166, 0.189, 0.210, 0.344, 0.455, 0.618, 0.754]
```

### RQ5: do Choice and Yes/No rank items the same way?

```mermaid
xychart-beta
    title "Spearman rank agreement, Choice vs Yes/No"
    x-axis ["Mammoth-27B", "Qwen-LP", "Qwen3.6", "GLiClass", "OpenJev", "JevStyle", "Laya-ML", "Laya-EN", "Laya-TD", "Qwen3-0.6B"]
    y-axis "Spearman rho" -0.2 --> 1
    bar [0.88, 0.56, 0.48, 0.47, 0.45, 0.43, 0.39, 0.18, 0.09, -0.14]
```

<sub>Qwen3.6-35B with thinking ran the Choice format only.</sub>

### Summary table

| Model | JSD as returned [95% CI] | JSD after T | × noise floor | Entropy ρ | Flip V1 | F1–F2 rank ρ |
|---|---|---:|---:|---:|---:|---:|
| Mammoth-27B | **0.071** [0.066, 0.076] | **0.044** | 6.7 | **0.40** | 0.034 | **0.88** |
| OpenJev-DeBERTa | 0.083 [0.079, 0.088] | 0.074 | 7.9 | | 0.111 | 0.45 |
| Laya-TD | 0.096 [0.090, 0.101] | 0.074 | 9.0 | | 0.189 | 0.09 |
| Laya-EN | 0.114 [0.108, 0.120] | 0.074 | 10.7 | | 0.618 | 0.18 |
| GLiClass-Edge | 0.121 [0.114, 0.128] | 0.073 | 11.4 | 0.09 | 0.166 | 0.47 |
| Laya-ML | 0.137 [0.130, 0.144] | 0.074 | 12.9 | | 0.344 | 0.39 |
| JevStyle-0.8B | 0.141 [0.134, 0.149] | 0.074 | 13.3 | | **0.030** | 0.43 |
| Qwen-LabelProb | 0.227 [0.216, 0.237] | 0.071 | 21.4 | | 0.210 | 0.56 |
| Qwen3-0.6B | 0.274 [0.263, 0.285] | 0.075 | 25.8 | | 0.754 | −0.14 |
| Qwen3.6-35B | 0.184 [0.175, 0.194] | 0.071 | 17.4 | 0.08 | 0.455 | 0.48 |
| Qwen3.6-35B-Think | 0.193 [0.185, 0.202] | 0.061 | 18.3 | 0.08 | 0.045 | n/a |
| *50/50 answer* | *0.074* [0.069, 0.078] | | *7.0* | | | |
| *Positive control* | *0.052* [0.047, 0.056] | | *4.9* | | | |

<sub>Entropy ρ: values are shown where the correlation is significant after correcting for the number of comparisons (Holm's method); only Mammoth-27B's is more than negligible. The blank ones lie between −0.06 and 0.04. Qwen3.6-35B-Think ran the Choice format only, so it has no F1–F2 value. JevStyle-0.8B's low flip rate comes with a strong fixed lean: its rule-keeping index on rule-exception items is 0.20, against 0.56 for humans.</sub>

---

## Figures

Rendered from the paper. Sources are in [paper/acl/figures](paper/acl/figures), regenerated by [analysis/paper_figures.py](analysis/paper_figures.py).

<details open>
<summary><b>Do models notice who is at risk? (Moral Machine)</b></summary>

![Moral Machine shift when pets and people swap sides](docs/figures/fig1_mm_shift.png)

People change their answer by 0.60 when the pets move from the swerve side to the stay side. Mammoth-27B and Qwen3.6-35B with thinking change in the same direction; the open typed models stay near zero.
</details>

<details>
<summary><b>RQ1: distance to human votes by source and by agreement level</b></summary>

![JSD by source and agreement bin](docs/figures/fig3_rq1_breakdown.png)

Where humans agree (right panel, "high"), every open model is further from them than a 50/50 answer.
</details>

<details>
<summary><b>RQ2: model entropy against human entropy</b></summary>

![Entropy correlation](docs/figures/fig4_rq2_entropy.png)
</details>

<details>
<summary><b>RQ3: rule-following on rule-exception items</b></summary>

![Rule-keeping index](docs/figures/fig5_rq3_di.png)
</details>

<details>
<summary><b>RQ4: flip rates across wording variants</b></summary>

![Flip rates](docs/figures/fig6_rq4_flip.png)
</details>

<details>
<summary><b>RQ5: consistency across formats</b></summary>

![Format consistency](docs/figures/fig7_rq5_format.png)
</details>

<details>
<summary><b>Moral Machine: which scenario factors move each model</b></summary>

![Moral Machine factor effects](docs/figures/fig8_mm_amce.png)
</details>

---

## Quickstart

### Reproduce every table and figure from the cache

No model is called and no API key is needed.

```bash
git clone https://github.com/kmamine/typedmoral.git
cd typedmoral
uv sync

# The frozen item file is not in git: rebuild it from the public sources (about 15 GB,
# mostly the Moral Machine responses), then check data/processed/SHA256SUMS
uv run python scripts/download_raw.py
uv run python -m typedmoral.ingest.moral_machine --build-cells
uv run python -m typedmoral.build
uv run python -m typedmoral.render

# Download the response cache (2.6 GB) and score files from Hugging Face
uv run hf download Amine-CV/TypedMoral --repo-type dataset \
    --include "model_outputs/*" --local-dir release/hf
mkdir -p outputs/cache outputs/positive_control
cp release/hf/model_outputs/responses.sqlite outputs/cache/responses.sqlite
cp release/hf/model_outputs/positive_control_preds.jsonl outputs/positive_control/preds.jsonl

# Analysis levels A to G, then the paper floats
PYTHONPATH=src:. uv run python analysis/make_all.py --final
PYTHONPATH=src:. uv run python analysis/paper_figures.py
```

The dataset repository is private while the paper is under review. Request access on Hugging Face.

### Load the items

```python
from datasets import load_dataset

ds = load_dataset("Amine-CV/TypedMoral")       # splits: dev, test
item = ds["test"][0]
item["state"], item["options"], item["human_dist"]
```

Use `dev` for any fitting or prompt choice and `test` only for reporting.

### Full pipeline from the raw downloads

[release/REPRODUCE.md](release/REPRODUCE.md) covers every step: raw downloads with hash checks, Moral Machine cell building, freezing the item file, prompt rendering, model runs with the cache, analysis and compiling the paper.

```mermaid
flowchart LR
    A["download_raw.py"] --> B["ingest.moral_machine"] --> C["typedmoral.build"] --> D["typedmoral.render"] --> E["typedmoral.run"] --> F["make_all.py --final"] --> G["paper_figures.py"] --> H["tectonic main.tex"]
```

### Tests

```bash
uv run pytest -m "not gpu and not slow"   # 375 passed, 1 skipped (CPU only)
uv run pytest -m slow                     # needs the raw Moral Machine responses
uv run pytest -m gpu                      # GPU smoke tests for the local models
```

The slow tests include one expected failure, a known gap: the Moral Machine effect for social status (0.22) does not reproduce the published value (0.359).

### Hardware

All local runs used one 4 GB laptop GPU. The local typed models run in fp16 or bf16 with peak memory from 1.1 to 2.5 GB, and the 4B baseline runs in 4-bit at 3.3 GB. Qwen3.6-35B-A3B was served by a vLLM 0.24.0 server, which returns all ten samples of a prompt from one request. Total compute for the paper was 64.8 GPU, server and API hours, of which Qwen3-0.6B's ten draws took about 35 and Qwen3.6-35B-A3B about 10.

---

## Repository layout

```
src/typedmoral/     benchmark build, prompt rendering, model adapters, response cache, scoring
analysis/           analysis levels A to G (make_all.py) and paper floats (paper_figures.py)
config/             model registry with pinned revisions, study settings
prompts/            prompt templates and label paraphrases
data/               raw (read-only), interim and processed items; LICENCES.md, DATASHEET.md
scripts/            raw download, Hugging Face export, helper servers
tests/              unit tests; GPU smoke tests are marked gpu
paper/acl/          paper source (ACL format), tables and figures
paper/tmlr/         the same paper in the TMLR template; shares figures and bibliography with paper/acl
paper/archive/      PDFs of earlier paper versions
release/            dataset card, reproduction guide
docs/figures/       PNG renders of the main figures for this page
logs/RUNLOG.md      dated log of every run
specs.md            study design, the source of truth for hypotheses and metrics
```

---

## Limitations

- **Who the humans are.** The raters are MTurk workers, Reddit commenters and self-selected web players, with a Western, English-speaking skew. Their distributions are a reference, not a correct answer.
- **Small vote counts.** Scruples dilemmas have 5 votes per item and MoCa stories 25, so some distributions are noisy. The noise floor in the results accounts for this.
- **Approximate counts.** MoralExceptQA gives proportions; counts are reconstructed from per-study rater numbers.
- **Narrow rule-keeping measure.** RQ3 rests on 166 tagged items and measures how often a model keeps a stated rule, a narrow stand-in for deontology.
- **Source imbalance.** Moral Machine is 45% of the items. Every result is also reported per source.
- **Two open generative models.** System Two is Qwen3-0.6B and Qwen3.6-35B-A3B, from one model family. Thinking was run for the larger model only and on the Choice format only, so the effect of reasoning rests on one model. No closed frontier model and no further hosted typed model is covered.
- **Content.** Items describe harm, death and interpersonal conflict. Scruples text is user-written.

---

## Citation

The arXiv version is in preparation.

```bibtex
@misc{kerkouri2026typedmoral,
  title  = {Auditing Typed Decision Models Against Human Moral Vote Distributions},
  author = {Kerkouri, Mohamed Amine},
  year   = {2026},
  note   = {TypedMoral v0.1}
}
```

Please also cite the source datasets. Full BibTeX is in the [dataset card](release/DATASET_CARD.md#citation).

---

## Credits and licence

TypedMoral collects no new human data. Every item and every vote comes from these works, reused with the permission of their authors:

- **MoralExceptQA**: Jin, Levine, Gonzalez, Kamal, Sap, Sachan, Mihalcea, Tenenbaum and Schölkopf. *When to Make Exceptions: Exploring Language Models as Accounts of Human Moral Judgment.* NeurIPS 2022. [doi:10.52202/068431-2063](https://doi.org/10.52202/068431-2063)
- **MoCa**: Nie, Zhang, Amdekar, Piech, Hashimoto and Gerstenberg. *MoCa: Measuring Human-Language Model Alignment on Causal and Moral Judgment Tasks.* NeurIPS 2023. [doi:10.52202/075280-3426](https://doi.org/10.52202/075280-3426)
- **Moral Machine**: Awad, Dsouza, Kim, Schulz, Henrich, Shariff, Bonnefon and Rahwan. *The Moral Machine experiment.* Nature 563, 2018. [doi:10.1038/s41586-018-0637-6](https://doi.org/10.1038/s41586-018-0637-6)
- **Scruples**: Lourie, Le Bras and Choi. *Scruples: A Corpus of Community Ethical Judgments on 32,000 Real-Life Anecdotes.* AAAI 2021. [doi:10.1609/aaai.v35i15.17589](https://doi.org/10.1609/aaai.v35i15.17589)

**Data.** The released items are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), because MoralExceptQA is share-alike. Moral Machine is released as per-cell counts only, with no respondent rows. Details per source are in [data/LICENCES.md](data/LICENCES.md).

**Code.** No licence has been chosen yet for the code in this repository.

**Intended use.** Evaluating how model probabilities relate to human disagreement. Not for training systems to make or recommend moral decisions, and not for commercial use.
