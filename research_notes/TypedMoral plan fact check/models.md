# System One typed-decision models: interfaces for adapters (Jev 1.13, Laya, other open Jev-like models)

Research date: 2026-10-24. Most sources are vendor docs, vendor blogs, Hugging Face model cards, or practitioner write-ups, and none is peer-reviewed. Benchmark numbers are self-reported unless noted otherwise.

## Jev: endpoint, auth, schema, primitives, probabilities, versioning, determinism, pricing, rate limits, gateway access, SDKs

### Takeaway
Jev is called with `POST https://api.typesafe.ai/v1/systemone`, using a bearer key conventionally held in `TYPESAFE_API_KEY`. A request carries `model`, `state` and a named `questions` map typed `noul`, `choice`, `score` or `box`. Choice and Score answers return full per-option or per-level `probabilities` plus `confidence`; Noul returns only P(true). There are no temperature or seed parameters, and TypeSafe nowhere documents whether the model is deterministic. `jev-latest` now points to 1.14.0 (released 2026-10-14), so an audit of 1.13 must send `model: "jev-1.13.0"` explicitly. Price is $0.042 per 1M input tokens and output is free. TypeSafe publishes no numeric rate limits.

### Cited Findings
**Endpoint, auth and SDKs**
- The endpoint is `POST https://api.typesafe.ai/v1/systemone` with headers `Authorization: Bearer <API_KEY>` and `Content-Type: application/json`. The key's environment variable is `TYPESAFE_API_KEY`. The Python SDK is `typesafe-sdk` (imported as `typesafe_sdk`, `TypeSafeClient(model="jev-latest")`) and the JS/TS SDK is `@typesafe-ai/sdk` (`new TypeSafeClient({ defaultModel: "jev-latest" })`) — [TypeSafe Quick start](https://docs.typesafe.ai/introduction/quickstart.md)
- An OpenAPI spec is published at https://api.typesafe.ai/openapi.json. `GET /v1/models` lists models and returns a `release_date` field — [TypeSafe docs index](https://docs.typesafe.ai/llms.txt); [Models](https://docs.typesafe.ai/models.md)
- The JS SDK exposes the error classes `RateLimitError`, `UnprocessableEntityError`, `AuthenticationError` and others, plus a `RetryPolicy`. The Python SDK has sync and async clients and a retries module — [TypeSafe docs index](https://docs.typesafe.ai/llms.txt)

**Request schema** (from [API: System One](https://docs.typesafe.ai/api/system-one.md))
- `model` (string, required): a name or alias such as `jev-latest`, `jev-preview` or a versioned ID.
- `state` (required): a string, a JSON object, or an array.
- `questions` (required): an object mapping a caller-chosen name to a Question, with minProperties 1. The names become the keys in `answers`.
- Optional `assets` (images). These need the header `TypeSafe-Danger-Zone-Images: true`.
- **noul:** `instructions` is optional (string, object, array or null). `criteria` is optional and takes the keys `true` and `false`.
- **choice:** `criteria` is required. It maps each option name to a description, or to null, in which case the option is read by its name alone. It takes 1 to 255 entries.
- **score:** `criteria` is required. It is an ordered array of 1 to 10 levels, and a level's position sets its score starting from 0.
- **box:** image bounding box. Only `jev-1.14.0` supports it ([Jev 1.14 blog](https://typesafe.ai/blog/jev-1-14)).

**Response schema** (from [API: System One](https://docs.typesafe.ai/api/system-one.md))
- The top level always has `model` (the versioned model that answered, which can differ from the alias you sent), `answers` and `usage` with `input_tokens` and `output_tokens`.
- **noul:** `{type, noul}`. `noul` is P(yes) in [0, 1]. There is **no `confidence` field and no two-way distribution beyond that single number.**
- **choice:** `{type, choice, confidence, probabilities}`. `choice` is the argmax name, and `probabilities` maps each name to a value, the values summing to about 1.
- **score:** `{type, score, confidence, legend, probabilities}`. `score` is the probability-weighted mean level and can be a non-integer. `legend` maps `"0"`, `"1"` and so on to the level labels, and `probabilities` is keyed the same way.
- `confidence` is a statistic computed from the distribution, not a separate model output. For choice it is (p_max − 1/n)/(1 − 1/n). For score it penalises probability placed far from the mode. For noul, TypeSafe suggests computing |2p − 1| yourself — [Confidence](https://docs.typesafe.ai/confidence.md)
- A third-party review reports that published Jev probability values fall on 0.01 increments — [remio review](https://www.remio.ai/post/jev-benchmark-finds-a-useful-decision-model-not-a-frontier-reasoner) (secondary source; not verified against the official docs)

**Request rules and errors**
- The body is at most 32 MiB of UTF-8 JSON with no BOM. `state`, `instructions` and `criteria` each nest at most 64 levels deep. Numbers must be finite. Gzip or zstd compression is accepted, one layer only — [Request rules and errors](https://docs.typesafe.ai/api/errors.md)
- Error codes: 400 (`max_tokens_exceeded` means the request is over the context length), 401, 413, 415, 422 (validation, with a `detail[]` of `{loc, msg, type}`), 429 (rate limit) and 529 (overloaded). TypeSafe advises exponential backoff on 429 and 529, and the SDKs retry by default — [Request rules and errors](https://docs.typesafe.ai/api/errors.md); [API: System One](https://docs.typesafe.ai/api/system-one.md)

**Context limits**
- The default per-request context is 64k tokens (state plus all questions) and the per-question context is 32k (state plus one question). This holds for both 1.13 and 1.14. Sending the header `TypeSafe-Danger-Zone-Long-Context: true` raises both limits to 262k, at the same price but "slower and less accurate". There is no separate cap on the number of questions — [Models](https://docs.typesafe.ai/models.md)

**Versions and pinning**
- Model IDs are `jev-1.13.0` and `jev-1.14.0`. `jev-latest` and `jev-preview` both point to `jev-1.14.0`, and "There is no preview build available right now." TypeSafe says aliases "can change without any change to your code" and recommends pinning a versioned ID if you have tuned thresholds against one version — [Models](https://docs.typesafe.ai/models.md)
- Jev 1.14 brings "small, subtle improvements to everything", with multilingual support as the largest gain. jev-1.13.0 "will be available for a while", and TypeSafe plans 60 days' notice before deprecating it. The blog post is dated 2026-10-14, but the page metadata says 2026-10-19 — [Jev 1.14 blog](https://typesafe.ai/blog/jev-1-14)

**Determinism**
- The API exposes no `temperature`, `seed` or sampling parameters, and the API page makes no statement about determinism — [API: System One](https://docs.typesafe.ai/api/system-one.md)
- The launch post describes a "hardware-aware" "parallel sampler" that "Generates all outputs in a single query". It says only that Jev "returns similar answers for similar inputs", which is not a guarantee of determinism — [Introducing System One Models & Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- Vercel describes Jev as a "probabilistic decision model" and makes no claim of determinism — [Vercel changelog](https://vercel.com/changelog/ai-gateway-now-supports-typesafe-clients-and-an-http-api-for-jev)
- Arize ran Jev and five LLMs ten times each across 10 evaluators and treats Jev's single probability as the uncertainty signal. Jev's AUROC for detecting its own errors was 0.95, against 0.62–0.84 for repeated LLM reruns — [Arize](https://arize.com/?p=32459) (vendor analysis)

**Pricing**
- Jev costs $0.042 per 1M input tokens ($42 per billion) for both 1.13 and 1.14. Output tokens are free — [Models](https://docs.typesafe.ai/models.md); [launch blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- TypeSafe says it "can't prove it isn't subsidized" and expects prices to fall — [launch blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev)

**Rate limits**
- Official: limits are set per organisation in tokens per second and requests per second, with no numbers published; you are pointed to the developer console. Requests over the limit get a 429 with `retry-after`. Higher limits come with custom or enterprise plans — [Models](https://docs.typesafe.ai/models.md)
- Third-party sources give conflicting numbers: 100,000 tokens and 80 requests per second ([NeuralTrust](https://neuraltrust.ai/blog/jev-typesafe-ai-security)) versus 2,400 requests and 6M tokens per minute ([innFactory](https://innfactory.ai/en/ai-models/typesafe-jev/)). Neither is verified.
- One guide reports that TypeSafe paused new signups on 2026-09-22 — [flaviocopes](https://flaviocopes.com/jev-api-key/) (unverified and time-sensitive)

**Gateways**
- **Vercel AI Gateway:** model ID `typesafe-ai/jev`. The HTTP route is `POST https://ai-gateway.vercel.sh/v1/evaluate` with a bearer `AI_GATEWAY_API_KEY`. The TypeSafe SDK works against the gateway with `baseURL: "https://ai-gateway.vercel.sh/typesafe"`, keeping the same `systemOne` calls. In the AI SDK the function is `experimental_evaluate` from `ai` — [Vercel changelog](https://vercel.com/changelog/ai-gateway-now-supports-typesafe-clients-and-an-http-api-for-jev)
- Price listings show versioned gateway IDs `typesafe-ai/jev-1.13.0` and `typesafe-ai/jev-1.14.0` — [cloudprice jev-1.13](https://cloudprice.net/models/typesafe-ai-jev-1-13). The Vercel changelog itself lists only `typesafe-ai/jev`.
- **Zuplo AI gateway:** `POST {app-url}/v1/systemone` with model `jev/jev-1.13.0`, `jev/jev-latest` or `jev/jev-preview`. Chat endpoints return 400 for Jev models — [Zuplo docs](https://zuplo.com/docs/ai-gateway/jev.md)
- A third-party review says Jev is listed on OpenRouter as `typesafe/jev-1.13` — [remio](https://www.remio.ai/post/jev-benchmark-finds-a-useful-decision-model-not-a-frontier-reasoner) (not verified)

### Inferences
- The adapter should send `"model": "jev-1.13.0"`, log `response.model`, and fail the run if any response reports a different version. An unpinned call now resolves to 1.14.0.
- For Noul, the adapter should build `{true: p, false: 1 − p}` itself. For Choice and Score it can use `probabilities` directly. `score` is an expected value, so derive the argmax level from `probabilities`.
- Non-determinism is not documented anywhere. A "parallel sampler" points to stochastic sampling, but this is an inference, not confirmed. The audit should measure run-to-run variance empirically, for example by repeating identical requests N times.
- The options listed in `criteria` and their order are part of the prompt, given Jev's first-option bias (see Caveats). Randomise or counterbalance option order.

### Gaps
- Numeric rate limits for a standard key (the official docs defer to the console).
- An official explanation of whether outputs are non-deterministic and why. None was found.
- Whether Vercel's `typesafe-ai/jev` supports explicit version pinning, and what it charges (the changelog gives no pricing).
- The parameter count and architecture are not disclosed.

## RLCD and TypeSafe's calibration numbers

### Takeaway
RLCD stands for "Reinforcement Learning for Calibrated Decisions". TypeSafe describes it only qualitatively, as training for "epistemically honest probabilities", and publishes no ECE or Brier figures. The only workflow evals use the average of two frontier LLMs' predictions as the reference, not human gold labels. The formal description of RLCD (proper-scoring-rule rewards) comes from Convai's open reimplementation, not from TypeSafe. The calibration numbers circulating for Jev 1.13 (ECE 0.144, Brier 0.148) are third-party measurements on the synthetic typed-decisions benchmark, which is itself teacher-labelled.

### Cited Findings
- TypeSafe names RLCD and says its optimisation target is "Calibrated decisions: answers with epistemically honest probabilities on System One tasks". It contrasts this with RLHF (human preference) and RLVR (verifiable rewards). It does not disclose the reward or scoring rule — [launch blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- TypeSafe's only calibration claim is "Calibrated: higher confidence means higher accuracy." It reports no ECE, Brier or reliability diagrams — [launch blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev); the [Models](https://docs.typesafe.ai/models.md) and [Confidence](https://docs.typesafe.ai/confidence.md) pages likewise give no numbers.
- The reference for the workflow evals is the average of GPT-6 Astra and Fable 5.1. TypeSafe acknowledges this biases results toward OpenAI and Anthropic models. The headline "193.6x faster, 444.6x cheaper" figures come from these evals — [launch blog](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- The 1.14 post mentions internal measurements but shares no figures — [Jev 1.14 blog](https://typesafe.ai/blog/jev-1-14)
- Convai describes its reimplementation of RLCD as follows: the policy reports a distribution, exploration adds zero-mean Gaussian noise to the logits, and the reward is a strictly proper scoring rule (log + spherical, plus ranked probability score for ordinal questions), with REINFORCE and a group-mean baseline (GRPO-style). This is Convai's reimplementation, not TypeSafe's disclosure — [Laya model card](https://huggingface.co/convaiinnovations/laya)
- On the typed-decisions benchmark (2,000 decisions), "published" figures for Jev 1.13.0 are accuracy 0.727, soft accuracy 0.580, Brier 0.148, ECE 0.144 and score MAE 0.391. The teacher self-agreement ceiling is 0.735 — [Laya typed-decisions card](https://huggingface.co/convaiinnovations/laya-typed-decisions). The dataset is [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions), and its "teacher" distributions are model-generated.
- The Laya card also quotes an ECE of 0.246 for Jev in a different comparison table, and reports that on DAIR Emotion Jev gave the true label zero probability on 16% of examples — [Laya card](https://huggingface.co/convaiinnovations/laya). These conflict with the 0.144 figure, probably because they come from different benchmarks.
- open-jev notes that TypeSafe "report[s] agreement with frontier models on private workflows" rather than accuracy against public gold labels — [open-jev-deberta-v3-large](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large)

### Inferences
- Any "Jev is calibrated" claim in the plan should be phrased as TypeSafe's qualitative claim. The figures available are third-party measurements, and the labels behind them are frontier-teacher distributions rather than human gold labels.

### Gaps
- An official definition of RLCD (reward, scoring rule, data) and official calibration numbers. Neither was found, and the launch-blog FAQ answers on training data and public benchmarks were missing from the extracted page.

## Laya (Convai Innovations): repos, variants, inference, options, context, licence, memory on a 4 GB GPU

### Takeaway
There are three Apache-2.0 checkpoints: `convaiinnovations/laya` (English, ModernBERT-large, 421M, 512 context), `convaiinnovations/laya-multilingual` (mmBERT-base, 322M, 1024 context, up to 8192) and `convaiinnovations/laya-typed-decisions` (ModernBERT-large, 421M, 1024 context, fine-tuned). The two subfolder variants are also bundled in the `laya` repo. Inference runs through the `laya` pip package (`laya.load(...)` or `Router`), not through transformers `pipeline` or `trust_remote_code`. The package accepts the same question schema as Jev and can serve a Jev-compatible `/v1/systemone` endpoint. The weights are about 0.8 GB in 16-bit, so a 4 GB GPU with fp16 autocast should be enough.

### Cited Findings
**Repos and variants**
- The family has three checkpoints: `convaiinnovations/laya` (repo root; ModernBERT-large; 421M; 512 context; English), `convaiinnovations/laya-multilingual` (mmBERT-base; 322M; 1024 context, up to 8k; 100+ languages) and `convaiinnovations/laya-typed-decisions` (ModernBERT-large; 421M; 1024 context; the four typed-decisions workflows). The root repo also holds `multilingual/` and `typed-decisions/` subfolders — [Laya card](https://huggingface.co/convaiinnovations/laya); HF listing via hf_fs
- "Zero-shot base" refers to `laya` and `laya-multilingual`. On typed-decisions they score only 0.362 and 0.342 (random 0.318, majority class 0.461). The 0.766 belongs to `laya-typed-decisions`, which was fine-tuned on that benchmark's 1,200-case train split (6,000 decisions) with RLCD plus soft cross-entropy against the teacher distributions — [typed-decisions card](https://huggingface.co/convaiinnovations/laya-typed-decisions); [Laya card](https://huggingface.co/convaiinnovations/laya)
- The `Router` will not pick typed-decisions automatically unless it is constructed with `auto_task_detection=True` — [typed-decisions card](https://huggingface.co/convaiinnovations/laya-typed-decisions)

**Inference interface**
- Install with `pip install laya` (Python 3.10 or newer). Load with `laya.load("convaiinnovations/laya")`, `laya.load("convaiinnovations/laya", subfolder="multilingual")` or `laya.load("convaiinnovations/laya-typed-decisions")`, then call `agent.predict(state, questions)`. Batch with `agent.predict_batch(states, questions)`. The `Router()` picks a checkpoint by script and language, and `Router().predict(..., model="typed-decisions")` overrides that choice — [Laya card](https://huggingface.co/convaiinnovations/laya); [typed-decisions card](https://huggingface.co/convaiinnovations/laya-typed-decisions)
- The root `config.json` contains only `{"model_type": "laya", "architectures": ["LayaTypedDecisions"]}` and is described as "for Hub download tracking". The repo holds `model.safetensors` (842,609,210 bytes), `rl_agent_config.json`, `rl_common.py` and `rl_agent_api.py`. The GitHub README never mentions `AutoModel`, `pipeline` or `trust_remote_code` — [HF repo files](https://huggingface.co/convaiinnovations/laya/tree/main); [GitHub](https://github.com/NandhaKishorM/laya)
- If `laya.load()` hangs, run with `USE_TF=0`. The cause is a TensorFlow/abseil deadlock — [Laya card](https://huggingface.co/convaiinnovations/laya)
- Questions use the same schema as Jev. A choice's `criteria` is a dict of label to description, a score's `criteria` is an ordered list, and `noul` takes only `instructions`, with optional `labels` for the false and true wording. An `option_order` parameter sets which option goes in which slot — [Laya card](https://huggingface.co/convaiinnovations/laya); [GitHub](https://github.com/NandhaKishorM/laya)
- Outputs: `result["answers"][q]` holds `choice`, `score` or `noul` (P(true)), plus `probabilities` for choice and score. `confidence` is 1 minus normalised entropy, which is a different formula from Jev's. `answer_confidence` is the probability of the reported answer. Setting `min_confidence` adds `low_confidence` and `abstention`. `result["routing"]` holds `model`, `repo`, `reason` and `detection` — [GitHub](https://github.com/NandhaKishorM/laya)
- `action.act_probability` "carries no usable signal yet" (AUROC 0.30); the card says to gate on `confidence` instead (AUROC 0.77) — [Laya card](https://huggingface.co/convaiinnovations/laya)
- `laya-serve` (`pip install "laya[serve]"`) exposes `POST /v1/systemone` with "the same request and response shape as TypeSafe Jev", and `/v1/systemone/batch` takes up to 64 states. It needs a bearer token only if `LAYA_API_KEY` is set, and it caps choice questions at 100 options — [Laya card](https://huggingface.co/convaiinnovations/laya); [GitHub](https://github.com/NandhaKishorM/laya)

**Architecture and context**
- Each model is an encoder plus a 2-layer decision head. Every option is scored at its own `[MASK]` marker and softmaxed within its question, so the answer space is defined per request. All questions in a call run in one forward pass — [Laya card](https://huggingface.co/convaiinnovations/laya)
- Context budgets: `laya` uses `max_len` 512 with `head_max_len` 192, leaving about 320 tokens for state. Multilingual and typed-decisions use 1024 with 256, leaving about 768 for state. Multilingual can run with `max_len=8192`. Options share the `head_max_len` budget, so the card says to keep choice questions under about 20 options. You can raise `agent.cfg["head_max_len"]` — [Laya card](https://huggingface.co/convaiinnovations/laya)
- The English config (`rl_agent_config.json`) has encoder `answerdotai/ModernBERT-large`, `amp_dtype` bf16, and post-hoc temperatures `[1.637, 1.251, 1.983]` with per-option-count buckets (for example `choice:11+` = 0.1006) — [rl_agent_config.json](https://huggingface.co/convaiinnovations/laya/blob/main/rl_agent_config.json)

**Licence and memory**
- All three checkpoints are Apache-2.0 — the model cards.
- Precision: on CUDA, Laya defaults to bf16 on compute capability 8.0 and above; `LAYA_CUDA_AMP=fp16` forces fp16. CPU runs fp32 by default. The three checkpoints total about 2.3 GB on disk. The README gives no VRAM figure. `Router()` keeps up to two checkpoints resident (`max_loaded=2`), and `max_loaded=1` is meant for memory-constrained hosts — [GitHub](https://github.com/NandhaKishorM/laya); [Laya card](https://huggingface.co/convaiinnovations/laya)
- Download sizes are about 808 MB for English and about 647 MB for multilingual — [Laya card](https://huggingface.co/convaiinnovations/laya)
- Speed: on a T4, one question takes 39.5 ms (English) or 32.8 ms (multilingual), and 10 batched questions take 158.6 or 72.3 ms — [Laya card](https://huggingface.co/convaiinnovations/laya)
- Determinism: the README does not promise it. It warns that batch shape can cause floating-point differences, and it ships a `verify/numerics_check.py` script — [GitHub](https://github.com/NandhaKishorM/laya)

### Inferences
- **4 GB GPU recipe** (my inference): `LAYA_CUDA_AMP=fp16 USE_TF=0`, then `laya.load(repo, device="cuda")` or `Router(max_loaded=1, device="cuda")`. Load one checkpoint at a time. A consumer 4 GB card is likely below compute capability 8.0, so it would default to fp16 anyway. 421M parameters × 2 bytes ≈ 0.84 GB of weights (consistent with the 842 MB safetensors), plus activations for 512–1024-token inputs. That should fit comfortably within 4 GB at small batch sizes. Avoid `max_len=8192` and large batches.
- To audit plain probabilities, read `probabilities` and ignore `confidence`, because Laya's and Jev's confidence formulas differ. Calibration depends on the shipped temperatures, and the card says the multilingual checkpoint "ships uncalibrated".
- `laya-serve` lets one HTTP adapter cover both Jev and Laya, as long as the 100-option cap and the required score-level descriptions are respected.

### Gaps
- No measured VRAM figure for Laya in fp16 on a 4 GB card. The estimate above is mine.
- Whether `laya.load` relies on transformers `trust_remote_code` internally. The evidence points to its own loader (`rl_common.py`), but I did not inspect the code.

## Small (~22M) "sys1 fast encoder" and other open Jev-like typed-decision models

### Takeaway
The ~22M model is `ashurath/sys1-fast-encoder-v2`: all-MiniLM-L6-v2 with a one-neuron head, served by the `sys1` package's `FastEngine`. Its calibration got worse after domain training, which its card documents. Other open Jev-shaped models include `sulabhkatiyar/sys1-nano` (32M, Ettin), `com-kotobalabs/open-jev-deberta-v3-large` (trained on public gold labels), and `yunqu/mentat-sys1-v0.3` (a LoRA on Qwen3.5-4B).

### Cited Findings
- `ashurath/sys1-fast-encoder-v2` is Apache-2.0 and built on `sentence-transformers/all-MiniLM-L6-v2` (22M parameters) with a one-neuron decision head. It scores each candidate option in one batched forward pass. Usage: `from sys1 import Choice, FastEngine; FastEngine("ashurath/sys1-fast-encoder-v2")`, from the GitHub repo ashutosh-rath02/sys1. It was trained on public HF datasets plus the train splits of `Luni/laya-jev-benchmark`. The card reports 91.3% accuracy on its own held-out set, 64.4% on agent-trace and 56.5% on phishing. Brier got worse (0.263 and 0.370) as the model "became more confident faster than it became more correct". It takes about 35 ms per decision on CPU — [sys1-fast-encoder-v2 card](https://huggingface.co/ashurath/sys1-fast-encoder-v2)
- `sulabhkatiyar/sys1-nano` is MIT-licensed, 32M parameters, built on `jhu-clsp/ettin-encoder-32m`, and loaded with the custom `sysone` client (`SysOne.from_pretrained`); AutoModel is not supported. Questions are passed as `options` lists. Choice and Score return `probs` in input order plus `argmax`, and Noul returns `p`. Context is 2,048 tokens by default, or 4,096 optionally. A `sys1-micro` sibling also exists — [sys1-nano card](https://huggingface.co/sulabhkatiyar/sys1-nano)
- `com-kotobalabs/open-jev-deberta-v3-large` is Apache-2.0. It handles choice with up to 255 options, score with 2–10 levels, and noul, all in one forward pass, through `typed_decisions.open_jev.OpenJev.from_pretrained(...).decide(state, questions)`. Context is 512 tokens and state is cut to 256. It was trained on gold labels from Banking77, SST-5 and BoolQ. In-domain it scores accuracy 0.854 (ECE 0.022); out of domain, 0.690 (ECE 0.035) — [open-jev card](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large)
- `yunqu/mentat-sys1-v0.3` is a PEFT LoRA on Qwen3.5-4B (Apache-2.0) with 16K context and a decision readout. It reports 204/231 on JevBench against Jev's 199, and a typed-decisions Brier of 0.054 against Jev's 0.148, citing StartLux results for the Jev figures — [mentat-sys1 card](https://huggingface.co/yunqu/mentat-sys1-v0.3)
- Many other "Jev"-named repos exist on HF (for example the autotrust JEV-9B/27B/35B and Jev-Style Qwen GGUFs). I did not inspect them — HF search via hf_fs.

### Inferences
- For a small open baseline, open-jev-deberta (public gold labels, reported ECE) and sys1-fast-encoder-v2 (22M) are the most transparent choices. sys1-nano offers 2k context.

### Gaps
- I did not verify the autotrust JEV-* models or the AnyJev library ([PyPI anyjev](https://pypi.org/project/anyjev/)), which turns any LLM into a Jev-style readout over label logits.

## Known caveats: typed readout vs label-probability baselines, sensitivity to label wording and order

### Takeaway
TypeSafe's own "jaggedness" page for Jev 1.13 admits a first-option bias, literal reading of wording, sensitivity to polarity mismatches, and weak numerical calibration of score levels. Laya's cards report label-driven noul failures and positional bias. I found no rigorous study showing that typed readouts beat or fail to beat plain label-probability readouts. The closest evidence is vendor or practitioner comparisons against LLM judges.

### Cited Findings
- Jev 1.13 caveats from TypeSafe itself: it "leans toward the option that comes first" (reorder options to check consistency), and it answers the literal question. Noul criteria with flipped polarity (true mapped to "no") hurt accuracy. Score levels are "weak in numerical calibration", so use them only against thresholds. It does not count reliably, reads dates as text, gets worse with large or irrelevant state, and is not robust to adversarial content in the state — [Jev 1.13 jaggedness](https://docs.typesafe.ai/model-jaggedness/jev-1.13.md)
- Laya: a `noul` "can follow its option labels instead of the state". On the English checkpoint the `false:`/`true:` rendering can dominate and produce a confident "no" on clearly positive input (issue #156). The suggested workaround is a two-option choice with neutral keys A and B — [Laya card](https://huggingface.co/convaiinnovations/laya)
- laya-multilingual has a position bias on score questions: it "rarely picks the first-listed level", 0 of 290 times in one run (issue #131) — [laya-multilingual card](https://huggingface.co/convaiinnovations/laya-multilingual)
- The English Laya checkpoint stays confident while wrong outside English. On Khmer it scored 0.000 accuracy at 0.952 confidence — [laya-multilingual card](https://huggingface.co/convaiinnovations/laya-multilingual)
- Jev beats Laya on high-cardinality label sets (Banking77: 0.870 against 0.425), because Laya's options share a fixed token budget — [Laya card](https://huggingface.co/convaiinnovations/laya)
- OpenRouter's comparison found that Jev matched an LLM judge on closed rubrics (accuracy 95.5% against 94.3%, Brier 0.043 against 0.054). On open rubrics the LLM judge tracked experts better (Spearman 0.72 against 0.47) — [OpenRouter blog](https://openrouter.ai/blog/tutorials/jev-vs-llm-as-a-judge/) (as summarised by search; not fetched)
- An AnyJev write-up says raw logit readouts over A/B/C favour the first option, and that debiasing cut the flip rate on reordering from 0.230 to 0.073 — [pyshine AnyJev](https://pyshine.com/AnyJev-Turn-Any-LLM-Into-A-Calibrated-Decision-Model/) (practitioner source)

### Inferences
- The audit should include an option-order permutation test and a label-wording paraphrase test, including noul polarity flips, for every model. Jev, Laya and LLM logit readouts all show position or label bias.

### Gaps
- I found no source establishing the specific claim that typed readouts don't beat plain label-probability readouts. Treat that claim as unverified until a primary source is identified.
