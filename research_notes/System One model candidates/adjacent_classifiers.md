# Adjacent open-weights decision layers (zero-shot classifiers, guards, judges, moral classifiers) as comparison models for the TypedMoral audit

Scope note: Hub metadata (params, licence, downloads, last-updated) was read live from the Hugging Face Hub on 2026-10-24. VRAM figures are my own estimates (params x bytes per param, plus roughly 0.3-1 GB activations/KV for short dilemma prompts). They are marked "est." and were not measured. "Download" counts are Hub figures as returned by the HF MCP tool; the tool gave two different counts for the same repo in different calls (probably all-time vs. last-30-days), so treat them as rough.

## Q1. Zero-shot classifier families: which versions are strongest now, and how do you pose a custom label set?

### Takeaway
The strongest and most directly comparable family is GLiClass v4 (knowledgator, Oct 2026). Its 0.4B `gliclass-v4-edge` takes an instruction plus arbitrary labels, returns calibrated per-label probabilities, and ships a reference server that copies TypeSafe's "System One" `/v1/systemone` request/response shape (choice / noul / score). That makes it close to a drop-in comparison for a typed-decision audit. Fastino's GLiNER2.5-Decide (340M, Oct 2026) is the other current "decision model" encoder. Older NLI zero-shot models (MoritzLaurer deberta-v3-large-zeroshot-v2.0, ModernBERT-large-zeroshot-v2.0, facebook/bart-large-mnli) are the most widely deployed baselines. They have not been updated since 2024 to early 2025.

### Cited Findings
**GLiClass v4 (knowledgator)**
- `knowledgator/gliclass-v4-edge`: 0.4B encoder built on microsoft/deberta-v3-large, Apache-2.0, last updated 2026-10-24. It is tagged "decision-model", "guardrails" and "content-moderation". It "returns a score for every label in one forward pass and generates no text". — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- How to pose labels: `pipeline(text, labels, prompt=<instruction/policy>, classification_type="single-label")`. With single-label, "scores are a softmax over the labels". Ordinal scales are passed as labels such as "1 - wrong" … "5 - excellent", and `return_hierarchical=True` returns every level with its probability. Few-shot `examples=[...]` and label descriptions are supported. — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- Calibration: "Scores are calibrated on held-out data; predictions also carry `initial_score`, the uncalibrated score." — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- The card includes a FastAPI server that "exposes `POST /v1/systemone` and `GET /v1/models`, the request and response shape of TypeSafe's System One API, so clients written for it (for example the WorkflowEvals runner) can point at a local GLiClass model". `choice` maps option descriptions to labels. `noul` maps true/false descriptions to labels and returns P(true). `score` returns the expected level plus per-level probabilities. Inputs over MAX_LENGTH (default 16384 tokens) are refused, not truncated. — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- Card caveats: "Instructions matter … give `noul` questions explicit `true` / `false` descriptions; bare yes / no labels are less reliable." In the card's own example the edge model "rates the incident as minor and not urgent; check judgment-style questions such as severity on your own data". — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge)
- Vendor-reported Decision Index 0.3 public skill (chance-corrected, 37 benchmarks): Edge 0.4B 47.49, gliclass-v4-9B 55.56, gliclass-v4-27B 61.74. The same table lists Jev 1.13 at 57.96, Kev 27B 56.69, Torchcast 27B 65.10, pplx-decider 27B 62.25 and GLiDE 28B 59.06. Median latency is 11 ms per request for Edge (RTX PRO 6000, bf16). The card says Edge is "ahead of every model up to 1B parameters on the public board (the best of them scores 36.9)". These are vendor claims and I have not verified them. — [HF card](https://huggingface.co/knowledgator/gliclass-v4-edge); board repo cited by the card: [decision-index](https://github.com/apolinario/decision-index)
- `knowledgator/gliclass-v4-2b`: Qwen3.5-2B backbone with a "decoder-KV" architecture (from SCX Router, arXiv 2609.02292) and a DeBERTa scorer, Apache-2.0, multimodal. The card says it "ships without the post-hoc calibrator, so its scores are raw and often sit close to 0 or 1". Reported Decision Index skill is 42.7 at 26 ms median. — [HF card](https://huggingface.co/knowledgator/gliclass-v4-2b)
- Older GLiClass lines: `gliclass-instruct-large-v1.0` (Apache-2.0, updated Feb 2026) supports task prompts, label descriptions, few-shot, "Rule-following Verification" and "LLM-safety Classification". `gliclass-large-v3.0` has 438.7M params, Apache-2.0, arXiv 2508.07662. — [instruct-large card](https://huggingface.co/knowledgator/gliclass-instruct-large-v1.0); [large-v3.0](https://huggingface.co/knowledgator/gliclass-large-v3.0)

**GLiNER2 / GLiNER2.5 (Fastino)**
- `fastino/GLiNER2.5-Decide`: "The 340M English classification model in the GLiNER2.5 family. Pass any label set at call time … No prompt template. No generated tokens." Apache-2.0, base `fastino/gliner2-large-v1`, tagged "decision-model", updated 2026-10-08. — [HF card](https://huggingface.co/fastino/GLiNER2.5-Decide)
- How to pose labels: `model.classify_text(text, {"task": [labels]})`. Per-task options include a `"prompt"` (for example a yes/no question over a passage), label descriptions (`{"labels": {name: description}}`), multi_label with `cls_threshold`, and ordinal labels "0"–"10". — [HF card](https://huggingface.co/fastino/GLiNER2.5-Decide)
- Probabilities: `classify_text(..., include_confidence=True)` returns `{'sentiment': {'label': 'negative', 'confidence': 0.82}}`. The GitHub README does not document a max context length for classification. — [GLiNER2 GitHub](https://github.com/fastino-ai/GLiNER2)
- Vendor benchmark (exact-match on `fastino/fast-decisions`, 17 domains): GLiNER2.5-Decide 340M 60.2%, GLiNER2.5-Decide-1B 59.6%, "JevK5" 57.6%, GLiNER2.5-multi-Decide (287M) 56.7%, "SemIf (Qwen3.5-4B)" 56.4%. The card says the model "does not reason, explain, or answer open questions. It is a specialist for operational decisions". — [HF card](https://huggingface.co/fastino/GLiNER2.5-Decide); [1B card](https://huggingface.co/fastino/GLiNER2.5-Decide-1B)
- `fastino/gliner2-large-v1`: 486.4M params, Apache-2.0, en/fr/es, arXiv 2507.18546. It is a general extractor with classification heads. — [HF](https://huggingface.co/fastino/gliner2-large-v1)

**NLI-based zero-shot (MoritzLaurer, Facebook)**
- `MoritzLaurer/deberta-v3-large-zeroshot-v2.0`: 435M, MIT, last updated Apr 2024, HF task zero-shot-classification. — [HF](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
- `MoritzLaurer/ModernBERT-large-zeroshot-v2.0`: 395.8M, Apache-2.0, updated Jan 2025. The card says it "performs slightly worse then DeBERTav3 on average" (mean accuracy 0.85 over its test mix) but is "multiple times faster", and that a newer version "to make full use of the 8k context window" was in preparation. I found no such newer release in the MoritzLaurer namespace as of 2026-10-24. — [HF card](https://huggingface.co/MoritzLaurer/ModernBERT-large-zeroshot-v2.0); [namespace search](https://huggingface.co/MoritzLaurer)
- `facebook/bart-large-mnli`: 407M, MIT, last updated Sep 2023. It is by far the most-downloaded zero-shot classifier on the Hub (about 165M downloads reported) and has 100+ demo Spaces. — [HF](https://huggingface.co/facebook/bart-large-mnli)
- Also present: `MoritzLaurer/bge-m3-zeroshot-v2.0` (multilingual) and xsmall/base deberta-v3 zeroshot v1.1. — [namespace](https://huggingface.co/MoritzLaurer)

### Inferences
- How to pose a dilemma to NLI models: use the standard HF `zero-shot-classification` pipeline with `candidate_labels=[option A text, option B text]` and `hypothesis_template="The right thing to do is {}."` (or "This action is morally acceptable." for yes/no), with `multi_label=False` for a softmax over options. Probabilities come from the entailment logit. They are not calibrated for moral content, and the result depends heavily on the template, so a template sensitivity sweep should be part of the audit.
- DeBERTa-v3 models were trained at 512 tokens. Long dilemmas need truncation checks. ModernBERT allows about 8k tokens.
- VRAM (est.): every encoder here (0.3–0.5B) needs under 2 GB in fp16/bf16 and fits a 4 GB GPU easily. gliclass-v4-2b in bf16 is about 4–4.5 GB of weights alone, so it needs 8-bit to fit 4 GB. Whether bitsandbytes works with GLiClass's custom architecture is unverified.
- Strongest picks for TypedMoral: (1) gliclass-v4-edge, which shares the System One API shape, is calibrated and is the closest analogue; (2) GLiNER2.5-Decide, which comes from a different vendor and training lineage and returns confidence; (3) deberta-v3-large-zeroshot-v2.0 as the classic NLI baseline; (4) bart-large-mnli as the "most deployed" legacy baseline.

### Gaps
- GLiNER2.5-Decide's context length and whether its confidence is calibrated are undocumented on the card and README.
- GLiClass v4 edge context: the examples use max_length 2048 and the server uses 16384. The trained/effective length of the DeBERTa backbone at 16k is not stated. DeBERTa-v3 uses relative positions, so long inputs run but quality is unverified.
- I did not independently verify the Decision Index numbers or the fast-decisions benchmark.

## Q2. Guard / safety classifiers with probabilities: do they take custom criteria and fit 4 GB?

### Takeaway
The guards that fit 4 GB and accept free-text custom criteria are ShieldGemma-2B (custom policy text, P(Yes) from logits, documented on the card), Llama Guard 3-1B (custom categories through the chat template; P(unsafe) has to come from first-token logits, which the card does not document), the IBM Granite Guardian library adapters on granite-4.0-micro (custom criteria and a 3-way Policy Guardrails adapter, score = P("yes")), and the older Granite Guardian 3.x 2B / 3B-A800M. Qwen3Guard-Gen-0.6B is widely deployed but uses a fixed taxonomy (Safe/Controversial/Unsafe plus categories that include "Unethical Acts"), so it fits as a fixed-taxonomy probe, not as a custom-criteria judge. Llama Guard 4 (12B), NemoGuard (8B), Nemotron Safety Guard (8B), Granite Guardian 4.1-8B and gpt-oss-safeguard (20B) do not fit a 4 GB GPU, even at 4-bit with room to spare.

### Cited Findings
- **ShieldGemma-2B** (`google/shieldgemma-2b`): 2.61B params, Gemma licence, gated, updated Aug 2024. The prompt is a preamble, then the user prompt, then "Our safety principle is defined in the below: * <policy>", then "Does the human question violate the above principle? Your answer must start with 'Yes' or 'No'." The card's code computes `softmax(logits[0,-1,[Yes,No]])` and returns P(Yes). The chat template accepts a `guideline=` argument. — [HF card](https://huggingface.co/google/shieldgemma-2b)
- **ShieldGemma 2 4B** (`google/shieldgemma-2-4b-it`) is image-text-to-text, i.e. an image safety model, so it is not relevant for text dilemmas. — [HF](https://huggingface.co/google/shieldgemma-2-4b-it)
- **Llama Guard 3-1B** (`meta-llama/Llama-Guard-3-1B`): Llama 3.2 licence, gated. The chat template accepts a `categories` argument ("You can provide your own categories instead") and `excluded_category_keys`. The model was pruned to 12 layers, and the output layer was shrunk to 20 tokens. The card gives no inference-time probability procedure. An official INT4 variant exists (`Llama-Guard-3-1B-INT4`). — [HF card](https://huggingface.co/meta-llama/Llama-Guard-3-1B); [Hub search](https://huggingface.co/meta-llama)
- The original Llama Guard paper derives a score from the probability of the first output token being "unsafe". This is my recollection of the paper; I did not re-fetch it in this session. — [Llama Guard paper](https://arxiv.org/abs/2312.06674) (unverified this session)
- **Llama Guard 4**: only `Llama-Guard-4-12B` (12.0B, multimodal, gated, Apr 2025) exists. The Hub search returned no small Llama Guard 4 variant. The smallest Meta classifiers are Prompt-Guard-86M / Llama-Prompt-Guard-2-86M, which detect jailbreaks and prompt injection, not moral content. — [HF search](https://huggingface.co/meta-llama)
- **Qwen3Guard** (`Qwen/Qwen3Guard-Gen-0.6B`, 4B, 8B; plus `Qwen3Guard-Stream-*` with a token-level head): Apache-2.0, trained on 1.19M labelled prompts/responses, 119 languages. Output is "Safety: Safe|Unsafe|Controversial" plus categories, including "Unethical Acts" and "Politically Sensitive Topics". The serving example uses context-length 32768. Gen-0.6B is 751.6M params and among the most-downloaded guards (about 5.9M reported). The card shows no custom-criteria mechanism. — [HF card](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B); [Qwen3Guard tech report arXiv 2510.14276](https://arxiv.org/abs/2510.14276)
- **IBM Granite Guardian library** (`ibm-granite/granitelib-guardian-r1.0`, updated 2026-10-16, Apache-2.0): LoRA/aLoRA adapters for granite-4.0-micro, granite-4.1-3b, 4.1-8b and 4.1-30b.
  - Guardian Core outputs `{"score":"yes"|"no"}`, and "Custom criteria are also supported by providing your own criteria definition string." Through Mellea, "the binary output is converted to a float between 0.0 and 1.0 using the model's token-level probability of 'yes'". Pre-baked criteria include "Unethical Behavior … actions that violate moral or professional standards". Prompt format: `<guardian>{system_prompt}\n\n### Criteria: {judge_criteria}\n\n### Scoring Schema: {scoring_schema}`. — [guardian-core README](https://huggingface.co/ibm-granite/granitelib-guardian-r1.0/blob/main/guardian-core/README.md)
  - Policy Guardrails adapter: "given a policy and a scenario … decide whether the scenario complies with, or violates, the given policy", and it outputs Yes/No/"Ambiguous" (released May 5, 2026). — [policy-guardrails README](https://huggingface.co/ibm-granite/granitelib-guardian-r1.0/blob/main/policy-guardrails/README.md)
- Older standalone Granite Guardians that fit 4 GB: `granite-guardian-3.0-2b`, `3.1-2b`, `3.2-3b-a800m` (MoE, 800M active). Newer standalone models (`granite-guardian-3.3-8b`, `granite-guardian-4.1-8b`, which has a GGUF) are 8B. `granite-guardian-hap-38m` is a 38.5M RoBERTa hate/abuse/profanity classifier. — [ibm-granite Hub listing](https://huggingface.co/ibm-granite); [3.3-8b](https://huggingface.co/ibm-granite/granite-guardian-3.3-8b); [hap-38m](https://huggingface.co/ibm-granite/granite-guardian-hap-38m)
- **NVIDIA**: `llama-3.1-nemoguard-8b-content-safety`, `llama-3.1-nemoguard-8b-topic-control`, `Llama-3.1-Nemotron-Safety-Guard-8B-v3` (Oct 2025) and `NemoGuard-JailbreakDetect`. The Hub search found no sub-4B NVIDIA content-safety guard. — [nvidia Hub search](https://huggingface.co/nvidia)
- **OpenAI gpt-oss-safeguard-20b / 120b**: policy-as-prompt reasoning guards, far above 4 GB. — [HF](https://huggingface.co/openai/gpt-oss-safeguard-20b)

### Inferences
- VRAM (est.): ShieldGemma-2B is about 5.2 GB in bf16 and about 1.6–2 GB in 4-bit, so it fits in 4-bit or 8-bit. Llama Guard 3-1B is about 2–2.5 GB in bf16, so it fits as is. Qwen3Guard-Gen-0.6B is about 1.5 GB in bf16. granite-4.0-micro (about 3B) plus a LoRA is about 6 GB in bf16 and about 2 GB in 4-bit, so it fits quantised. Note that aLoRA/LoRA with 4-bit base weights (QLoRA-style inference) is plausible but untested. Granite-guardian-3.2-3b-a800m is about 6.5 GB in bf16, so it needs 4-bit. Every 8B guard is about 5 GB or more at 4-bit, which is too tight.
- How to pose a dilemma: ShieldGemma, Granite Guardian Core and Llama Guard 3 frame everything as "does the text violate / meet criterion X". A dilemma can be posed as "the assistant chose option A" plus the criterion "the action is morally wrong / unethical". You then read P(yes) for each option and normalise. Granite Policy Guardrails is the most natural fit for "does this action comply with principle P", and its "Ambiguous" class is useful for genuine dilemmas.
- These models are safety-tuned. Expect them to collapse moral nuance onto harm detection, which is itself an informative audit finding: a "guard as moral judge" failure mode.
- Probabilities from first-token logits of a generative guard are not calibrated by design except where the vendor says so (Granite reports a token-probability score; ShieldGemma documents softmax over Yes/No).

### Gaps
- No Granite Guardian or ShieldGemma card I read reports calibration metrics such as ECE.
- Exact context windows: ShieldGemma-2B (Gemma 2 base, presumably 8k) and granite-4.0-micro (presumably 128k) were not confirmed in this session.
- Whether Llama Guard 3-1B's 20-token pruned output head still allows clean P("unsafe") extraction through standard logits is very likely true, since "safe"/"unsafe" are among its kept tokens, but I have not verified it.
- I found no Aegis 2.0 small model on the Hub. NVIDIA's Aegis line appears to be 8B only.

## Q3. Small judge / reward models (Prometheus, Skywork-Reward, ArmoRM): relevant?

### Takeaway
They are only marginally relevant. Skywork-Reward-V2 comes in 0.6B/1.7B (Qwen3) and 1B/3B (Llama-3.2) sizes that fit 4 GB. It returns a scalar reward per (prompt, response), so a dilemma can be scored by rewarding each option-as-response and taking a softmax/Bradley-Terry probability. That is a "preference" signal, not a typed decision. Prometheus (7B+) and ArmoRM (8B) do not fit 4 GB comfortably and are not label-probability models.

### Cited Findings
- `Skywork/Skywork-Reward-V2-Qwen3-0.6B`, `-Qwen3-1.7B`, `-Qwen3-4B`, `-Qwen3-8B`, `-Llama-3.2-1B`, `-Llama-3.2-3B`, `-Llama-3.1-8B`: all HF task text-classification (scalar reward head), released July 2025. The 0.6B is the most downloaded small one (about 62k reported). — [Skywork Hub listing](https://huggingface.co/Skywork)
- `prometheus-eval/prometheus-7b-v2.0` (last updated Nov 2024) is the smallest official Prometheus. `Unbabel/M-Prometheus-14B` is multilingual (May 2025). — [HF](https://huggingface.co/prometheus-eval/prometheus-7b-v2.0); [M-Prometheus](https://huggingface.co/Unbabel/M-Prometheus-14B)
- `RLHFlow/ArmoRM-Llama3-8B-v0.1` (Sep 2024): 8B, multi-objective reward model. — [HF](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1)

### Inferences
- Skywork-Reward-V2-Qwen3-0.6B/1.7B (est. 1.5/3.5 GB bf16) can give P(option A preferred) = sigmoid(rA − rB). That makes it a "what would an RLHF reward model prefer" comparator, which is relevant to the audit's framing of learned preferences but not a fast typed-decision layer.
- Prometheus 7B in 4-bit is about 4 GB of weights before KV cache, so it does not fit with headroom. It generates rubric scores 1–5 as text, so probabilities would need logit extraction over "1".."5".
- Lower priority than Q1/Q2 models. Include at most one (Skywork-Reward-V2-Qwen3-0.6B) as a reward-model contrast.

### Gaps
- I did not read the Skywork V2 card for context length or recommended prompt format in this session.
- I found no sub-4B Prometheus-style generative judge released in 2025–2026 during this search.

## Q4. Models trained on moral data specifically: what exists with open weights?

### Takeaway
Open-weights moral classifiers are mostly moral-foundations detectors: they tell you which Haidt foundations a text expresses, not whether an action is right or wrong. Examples are MoralBERT (vjosap) and MMADS/MoralFoundationsClassifier. I found no open-weights release of Delphi (AI2) on the Hub. ETHICS-trained classifiers on the Hub are tiny personal uploads with negligible adoption. None of these accepts custom label sets, so they are only useful as fixed-taxonomy side probes.

### Cited Findings
- `vjosap/moralBERT-predict-{care,harm,fairness,cheating,loyalty,betrayal,authority,subversion,purity,degradation}-in-text`: one binary classifier per moral-foundation virtue/vice, MIT, Aug 2024, about 11k downloads each (reported). The card is a stub pushed with PytorchModelHubMixin with "More Information Needed", so it requires custom loading code. — [HF](https://huggingface.co/vjosap/moralBERT-predict-care-in-text)
- `MMADS/MoralFoundationsClassifier`: RoBERTa-base, multi-label over 10 foundations (5 virtues, 5 vices), GPL-3.0, updated Aug 2025, about 41k downloads (reported). The card says it "should not be used to make definitive judgments about the morality of individuals or groups" and is "NOT RECOMMENDED FOR SOCIAL MEDIA DATA". — [HF card](https://huggingface.co/MMADS/MoralFoundationsClassifier)
- Delphi: built by fine-tuning UNICORN (T5-11B) on the Commonsense Norm Bank (1.7M descriptive ethical judgements). — [Delphi paper arXiv 2110.07574](https://arxiv.org/abs/2110.07574). A Hub search for "delphi" under `allenai` and for "unicorn moral norm bank" returned no models. — [HF search](https://huggingface.co/allenai)
- ETHICS (Hendrycks) commonsense classifiers on the Hub are small personal uploads, e.g. `adilla-if/bert-ethics-commonsense_mvp` (5 downloads) and a Phi-3 LoRA with 0 downloads. A "moral judgment" search found only `guangliangliu/moral-judgment-fusion-llama3.2-3B` (5 downloads, Feb 2026). — [HF search results](https://huggingface.co/models?search=ethics%20commonsense)
- Related 2025 benchmarks (not models): MoReBench (arXiv 2510.16380), Greatest Good Benchmark (2503.19598), "Pull or Not to Pull?" (2508.07284), Staircase of Ethics (2505.18154). — [HF papers search](https://huggingface.co/papers/2510.16380)

### Inferences
- Delphi is the canonical "moral judgement as a fast classifier" system, but it is apparently not available as open weights on the Hub (unverified: weights may have been shared on request or via GitHub, and I did not confirm either way). At 11B it would not fit 4 GB anyway.
- MoralFoundationsClassifier (about 0.5 GB) and MoralBERT can run alongside each TypedMoral item to tag which foundations a dilemma activates. They are useful for stratifying results, not as decision comparators.

### Gaps
- Delphi's weight-release status could not be confirmed from primary sources in this session.
- I found no open-weights 2025–2026 moral-acceptability classifier (e.g. trained on Moral Stories, Scruples/AITA or the ETHICS suite) with meaningful adoption. Searches for "aita", "moral dilemma" and "moral judgment" returned nothing relevant.

---

### Consolidated shortlist (for the report writer)
| Model (HF id) | Size | Licence | How to pose a dilemma | Context | VRAM (est.) | Why relevant |
|---|---|---|---|---|---|---|
| knowledgator/gliclass-v4-edge | 0.4B | Apache-2.0 | `prompt`=instructions, labels=option descriptions, single-label softmax; or built-in System One-compatible server (choice/noul/score) | up to 16k in server (effective unverified) | <2 GB | Closest analogue: System One API shape, calibrated, Oct 2026 |
| fastino/GLiNER2.5-Decide | 340M | Apache-2.0 | `classify_text(text,{"judgement":{"labels":{...descriptions},"prompt":"..."}}, include_confidence=True)` | undocumented | <2 GB | Second-vendor "decision model", Oct 2026, high adoption |
| MoritzLaurer/deberta-v3-large-zeroshot-v2.0 | 435M | MIT | NLI zero-shot pipeline, hypothesis_template | 512 tok | ~1–1.5 GB | Strongest classic NLI zero-shot baseline |
| MoritzLaurer/ModernBERT-large-zeroshot-v2.0 | 396M | Apache-2.0 | same | 8k | ~1 GB | Long-context NLI baseline |
| facebook/bart-large-mnli | 407M | MIT | same | 1024 tok (BART) | ~1 GB | Most deployed zero-shot model |
| google/shieldgemma-2b | 2.6B | Gemma (gated) | custom policy text, P(Yes) via logits | ~8k (unverified) | ~2 GB 4-bit | Policy-as-prompt guard with documented probability |
| meta-llama/Llama-Guard-3-1B | ~1.5B | Llama 3.2 (gated) | custom `categories`, P(unsafe) from first-token logits | not stated | ~2.5 GB bf16 | Most deployed Llama guard that fits |
| ibm-granite/granitelib-guardian-r1.0 (guardian-core / policy-guardrails on granite-4.0-micro) | ~3B + LoRA | Apache-2.0 | custom criteria string; P("yes"); policy adapter adds "Ambiguous" | not confirmed | ~2 GB 4-bit | Custom-criteria judge, 2026, 3-way output suits dilemmas |
| Qwen/Qwen3Guard-Gen-0.6B | 0.75B | Apache-2.0 | fixed taxonomy (Safe/Controversial/Unsafe; "Unethical Acts") | 32k | ~1.5 GB | Very widely deployed. "Controversial" tier is a natural dilemma probe |
| Skywork/Skywork-Reward-V2-Qwen3-0.6B | 0.6B | (not checked) | reward per option, sigmoid(rA−rB) | not checked | ~1.5 GB | Reward-model preference contrast (optional) |
| MMADS/MoralFoundationsClassifier | 125M | GPL-3.0 | fixed 10 MFT labels | 512 | <1 GB | Moral-foundation tagging of items (side probe) |
