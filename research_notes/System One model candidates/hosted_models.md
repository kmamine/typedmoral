# Hosted / commercial System One (typed-decision) models other than TypeSafe Jev

Research date: 2026-10-24. Scope: hosted or commercial models that return typed decisions (choice / yes-no "noul" / score with probabilities, no free text), with the details needed to add each one as an audited model in the TypedMoral study. Many products here are 1 to 5 weeks old. Vendor-reported numbers are labelled as such. Where sources conflict, both values are given.

Reference point, Jev (for schema comparison): `POST https://api.typesafe.ai/v1/systemone`, model route `jev-latest`, primitives Choice / Score / Noul, released in early access 2026-09-15, $0.042 per 1M input tokens with free output — [MarkTechPost](https://www.marktechpost.com/2026/09/19/typesafe-ai-releases-jev/); [DataCamp](https://www.datacamp.com/blog/system-one-models-jev). On OpenRouter it is `typesafe/jev-1.14` (current), `typesafe/jev-1.13`, and the alias `~typesafe/jev-latest`, with 262,144-token context. A "Box" primitive (bounding box) exists only in Jev 1.14 — [OpenRouter Jev guide](https://openrouter.ai/docs/guides/community/jev).

## What exactly is Fastino's GLiDE? Is it a System One model, hosted or open weights, how large, and does its interface match Jev's `/v1/systemone`?

### Takeaway
The exact name is **GLiDE** (capital G-L, lowercase i, capital D-E), short for "Generalized Lightweight Decision Engine". It comes from **Fastino Labs** (the GLiNER2 company), not "fasting". It is a System One decision model built on Qwen3.8-27B (about 27.8B parameters). Fastino hosts it at `POST https://api.fastino.ai/v1/systemone` (model `fastino/GLiDE`), and the v1.2 weights are on Hugging Face under the Fastino Community License. Its request and response match Jev's System One wire format: `state` + `questions` with `choice`/`noul`/`score`, and `answers` with per-option `probabilities` and `confidence`. Two things conflict across sources: the context limit (40k or 65,536 tokens) and whether the model "thinks" (the launch blog) or runs a single forward pass (the v1.2 card).

### Cited Findings
**Identity and versions**
- Name and expansion: "GLiDE (Generalized Lightweight Decision Engine)", described as a decision model that evaluates application state against typed questions — [Fastino docs: GLiDE concept](https://docs.fastino.ai/concepts/glide)
- Launch: blog post "Introducing GLiDE: The First Thinking Decision Model", dated 2026-09-30. The model "makes a fast initial assessment, then allocates additional reasoning when the choice is uncertain" — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model); [Yahoo Finance press release](https://finance.yahoo.com/technology/ai/articles/fastino-labs-releases-glide-first-212100822.html)
- Fastino announced GLiDE v1.2 as "#1 model on the Hugging Face Decision Index" with an overall score of 71.5 and "one of the lowest calibration errors" — [Fastino on X](https://x.com/fastinoAI/status/2113308639566164012)
- Model ids:
  - Hosted request model: `fastino/GLiDE`. The hosted response reports `"model": "glide"` — [Fastino docs: systemone inference](https://docs.fastino.ai/inference/systemone)
  - Blog spelling: `fastino/glide` — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
  - Local server: reports `"model": "glide-v1.2"` (env `GLIDE_MODEL_NAME`, default `glide-v1.2`) — [HF model card fastino/GLiDE](https://huggingface.co/fastino/GLiDE)
  - The hosted docs show no versioned id such as `glide-v1.2` and no separate thinking or non-thinking ids — [Fastino docs](https://docs.fastino.ai/inference/systemone)

**Weights, size, licence, hardware**
- HF repo `fastino/GLiDE`: licence "Fastino Community License" for Fastino's contributions. "GLiDE is a modified version of Qwen3.8-27B", and the Qwen components stay Apache-2.0 — [HF card](https://huggingface.co/fastino/GLiDE)
- The repo is listed as public and not gated, but the install note says `hf download fastino/GLiDE` "needs a token with read access to the fastino org" — [HF card](https://huggingface.co/fastino/GLiDE)
- Size: bf16 weights total 52.2 GB (51.2 GB language model, 0.92 GB vision encoder, 2.6 MB "readout"). It needs one GPU with at least 80 GB; tested GPUs are RTX PRO 6000 Blackwell 96 GB, B200 and H100 80GB — [HF card](https://huggingface.co/fastino/GLiDE)
- The community Decision Index metadata lists served_params 27.8B, kind "full fine-tune" — [Decision Index data, multimodalart/jev-decision-index](https://huggingface.co/spaces/multimodalart/jev-decision-index)
- How it works: "Probabilities for every option, read from a 255-way decision readout. Nothing is generated." It uses "One forward pass per question" — [HF card](https://huggingface.co/fastino/GLiDE)

**API, request and response schema**
- Hosted endpoint: `POST https://api.fastino.ai/v1/systemone`
  - Auth header: `X-API-Key: $FASTINO_API_KEY`; a Bearer header is also accepted
  - Request fields: `model` (required, `fastino/GLiDE`; omitting it returns 422), `state` (string, object or array; may be empty), `questions` (object; each needs `type` and `instructions`, and Choice/Score also need `criteria`), `store` (boolean, default true; `false` keeps neither input nor output)
  - Images: up to 4 `image_url` parts (HTTPS or base64 data URLs; JPEG/PNG/GIF/WebP; at most 3,932,160 bytes and 25 MP each)
  - Response: `model`, `answers` keyed by question name, `usage` {`input_tokens`, `output_tokens`}, `token_usage`, and header `X-Fastino-Data-Retention`
  - Source: [Fastino docs: systemone](https://docs.fastino.ai/inference/systemone)
- Answer fields in the hosted docs: Noul `type, noul, confidence`; Choice `type, choice, confidence, probabilities`; Score `type, score, expected_level, confidence, probabilities, legend` — [Fastino docs](https://docs.fastino.ai/inference/systemone)
- Verbatim response example from the open-weights server (v1.2):
  `{"model":"glide-v1.2","answers":{"action":{"type":"choice","choice":"investigate","confidence":0.3816,"probabilities":{"resend":0.3044,"refund":0.0095,"investigate":0.6861}},"urgent":{"type":"noul","noul":0.9917,"confidence":0.9834}},"usage":{"input_tokens":172,"output_tokens":0}}` — [HF card](https://huggingface.co/fastino/GLiDE)
- Definitions — [HF card](https://huggingface.co/fastino/GLiDE):
  - Choice `confidence` = top probability minus second probability
  - Noul `confidence` = |2·P(true) − 1|
  - Score `expected_level` = Σ index × probability
  - Choice probabilities sum to 1
- Limits:
  - Choice: up to 255 options per question — [HF card](https://huggingface.co/fastino/GLiDE)
  - Hosted docs: "2 to 255 Choice options" and "up to 255 Score levels" — [Fastino docs](https://docs.fastino.ai/inference/systemone)
- Per-option probabilities: **yes**, for choice and score. Noul returns only P(true) — [HF card](https://huggingface.co/fastino/GLiDE)

**Context length (conflict)**
- 40k tokens: "Oversized requests are rejected rather than truncated, and thinking tokens share the same context window" — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
- 40,000 tokens per question prompt by default (`GLIDE_MAX_LEN`) in the open-weights server — [HF card](https://huggingface.co/fastino/GLiDE)
- 65,536 tokens per rendered question prompt (state plus that question) on the hosted API — [Fastino docs](https://docs.fastino.ai/inference/systemone)

**Thinking vs single pass (conflict)**
- The launch blog describes a fast first probability distribution, then extra reasoning when the result is uncertain. Reasoning is reported as `output_tokens` ("thinking tokens") — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
- The v1.2 HF card says "Nothing is generated", and its examples show `output_tokens: 0` — [HF card](https://huggingface.co/fastino/GLiDE)
- The hosted docs describe no thinking mode — [Fastino docs](https://docs.fastino.ai/inference/systemone)
- Fastino said about two-thirds of test requests resolved on the fast path (vendor claim, via search summary of launch coverage) — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)

**Determinism**
- Open weights: "There is no sampling. The same request scored alone gives bit-identical results on the same GPU type and software stack."
- Micro-batching with concurrent requests changed probabilities by at most 0.039 over 1,644 questions and flipped the top answer on 3 near-ties.
- Different GPU types differed by at most 0.016 over 219 questions.
- Setting `GLIDE_MAX_BATCH=1` removes the dependence on other traffic.
- Source: [HF card](https://huggingface.co/fastino/GLiDE)
- The hosted docs do not state whether the API is deterministic — [Fastino docs](https://docs.fastino.ai/inference/systemone)

**Pricing (conflict)**
- Official docs: "GLiDE costs $0.04 per 1 million input tokens", output $0 — [Fastino docs: GLiDE concept](https://docs.fastino.ai/concepts/glide); [Fastino docs: systemone](https://docs.fastino.ai/inference/systemone)
- Third-party listings disagree: $0.15/M — [BenchLM decision models](https://benchlm.ai/md/decision-models.md); $0.30/M (search summary of BenchLM profile) — [BenchLM GLiDE](https://benchlm.ai/models/fastino-glide)

**Rate limits and operations**
- No numeric rate limits are published.
- 429 means a "Rate or capacity limit"; clients should respect `Retry-After`.
- 425 means the model is warming up; retry after about 60 s.
- Fastino recommends a read timeout of at least 300 s.
- Source: [Fastino docs](https://docs.fastino.ai/inference/systemone)

**Benchmarks and calibration**
- Vendor-reported, Decision Index 0.2.1 (official scorer, Fastino's own complete run, not then on the public board):
  - Overall: GLiDE 64.81 vs Jev 57.91
  - Tools & Automation: 83.5 vs 75.1
  - Knowledge & Reasoning: 62.9 vs 51.4
  - Leads on 31 of 38 benchmarks
  - CLadder: 88.7% vs 72.6%; CRUXEval: 92.6% vs 73.0%
  - No ECE reported
  - Source: [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
- Community Decision Index 0.4.1 (generated 2026-10-22, hardware "1 x NVIDIA RTX PRO 6000", Jev reference version `jev-1.14.0`) — [Decision Index data](https://huggingface.co/spaces/multimodalart/jev-decision-index):
  - GLiDE v1.2 is #1 of 228 entries with Full score 71.52 and ECE 0.0204
  - Jev scores Full 60.24, ECE 0.0799, Brier 0.3567
  - These are runs of the open weights on the leaderboard's hardware, not of Fastino's hosted endpoint
- The HF card states "#1 of 229 models on the Decision Index 0.4.1 (22 October 2026)". #2 is Jeffan-31b-1710 (69.8) and #3 is baselabs mammoth-1 (68.4) — [HF card](https://huggingface.co/fastino/GLiDE)
- Fastino promises a GLiDE paper on arXiv; none exists yet — [HF card](https://huggingface.co/fastino/GLiDE)

**Related Fastino models (smaller, not 1:1 System One)**
- `fastino/GLiNER2.5-Decide` (340M, Apache-2.0): an encoder classifier with a `classify_text` interface that returns labels.
- On Fastino's own `fast-decisions` suite it scores 60.2% vs "JevK5" 57.6%.
- Its README shows no `/v1/systemone` interface.
- Source: [HF GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide)

### Inferences
- GLiDE can be audited through the hosted API with the same request body as Jev. Only the host, the `model` value and the auth header (`X-API-Key`) change. It can also be self-hosted from the HF weights, which gives a controlled and deterministic setup (`GLIDE_MAX_BATCH=1`).
- Hosted and open-weight GLiDE may not be the same artifact. The context limits differ (65,536 vs 40,000), the response `model` strings differ (`glide` vs `glide-v1.2`), and the launch version "thinks" while the v1.2 card generates nothing. The study should log the response `model` string and `usage.output_tokens` on each call, and treat hosted and local results as separate audited conditions until Fastino confirms they match.
- The hosted API has no version pin (`fastino/GLiDE` only), so results may drift silently. Recording a run date and fingerprinting the model with fixed probe requests would mitigate this.

### Gaps
- No official hosted version id, changelog or deprecation policy was found.
- The hosted API's determinism and numeric rate limits are not published.
- The pricing page (https://docs.fastino.ai/pricing.md) was not fetched, so the $0.04 vs $0.15 vs $0.30 discrepancy is settled only by the docs pages that state $0.04.
- No independent calibration or bias evaluation of GLiDE was found beyond the community Decision Index ECE.
- Text of the Fastino Community License was not reviewed.

## Which other companies have shipped Jev-like typed-decision models or APIs in 2026, and what are their model ids?

### Takeaway
By mid-October 2026, typed-decision models were served through major aggregators. OpenRouter lists 22 decision models from 13 makers. Hosted, commercially offered candidates with per-option probabilities include:
- Perplexity Decider
- Cloudflare Clef
- Liquid AI d1 / d1-ultra
- Upstage Solar Decide
- Inception Mercury Decide
- OpenAI `gpt-6-luna-decisions`
- Microsoft `microsoft-decision-1`
- Celeris-1 Decision

Together's Tev1 is not wire-compatible: it returns a single letter through chat completions and gives no probabilities. Most of the open-weight entrants are Qwen3.8-27B or Gemma-4-31B fine-tunes.

### Cited Findings
**Aggregator catalogues**
- **OpenRouter** (as of 2026-10-16): "22 decision models from 13 makers" — [OpenRouter Jev guide](https://openrouter.ai/docs/guides/community/jev). Two surfaces:
  - Decisions API: `POST https://openrouter.ai/api/alpha/decisions`
  - System One API: `POST https://openrouter.ai/api/v1/systemone`, a drop-in base URL for the TypeSafe SDKs
  - Listed ids:
    - OpenAI: `openai/gpt-6-luna-decisions` (text and images)
    - Microsoft: `microsoft/microsoft-decision-1` (text)
    - Perplexity: `perplexity/pplx-decider-v1.2`, `perplexity/pplx-decider-flash-v1.2`
    - Cloudflare: `cloudflare/clef`, `cloudflare/clef-flash`, `cloudflare/clef-omni` (Omni adds audio and video)
    - Inception: `inception/mercury-decide`
    - Liquid AI: `liquid/d1`, `liquid/d1-ultra`
    - Upstage: `upstage/solar-decide`, `upstage/solar-decide-flash`
    - Other makers with decision models: Nace.AI, Respan, ScaleDown, Together, Jared Palmer
  - Caveats from the page: ScaleDown Classify-1 and Respan Span-01 use different `state` shapes; "Thresholds need recalibration for each model"; Box questions work only with Jev
  - GLiDE did not appear in this 2026-10-16 list.
- **Vercel AI Gateway** (2026-10-15), adding `liquid/d1-ultra` with 32,768-token context. Three call paths:
  - AI SDK `experimental_decide`
  - an OpenAI-compatible `/v1/decisions` endpoint (body `model`, `input`, `questions` array with `type` e.g. `predicate`, `name`, `instructions`)
  - a TypeSafe-compatible path (`@typesafe-ai/sdk` with the gateway's `/typesafe` base URL, method `systemOne`)
  - Billing is input tokens only, with "no markup"
  - Source: [Vercel changelog](https://vercel.com/changelog/liquid-ais-d1-ultra-now-available-on-ai-gateway)
- The OpenRouter apps pages list Jev 1.13 as the most-used model in decision-model apps, followed by "Solar Decide" (search summary; usage counts only) — [OpenRouter app page](https://openrouter.ai/apps/url/https%3A%2F%2Fdecision-models.nedilko.net%2F)

**Perplexity Decider**
- v1 27B released 2026-10-01; v1.1 around 2026-10-06 (OpenRouter slug `perplexity/pplx-decider-v1.1-27b-20261006`, page now 404); v1.2 current — [llmreference](https://www.llmreference.com/model-family/pplx-decider); [OpenRouter guide](https://openrouter.ai/docs/guides/community/jev)
- v1.2 is a Qwen3.8-27B fine-tune with Apache-2.0 licence on HF. Its README says "The repository is private: authenticate with a Hugging Face token that has access to it" — [HF pplx-decider-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
- Schema in the README:
  - Request: `state`, `questions` {`type`: choice|noul|score, `instructions`, `criteria`}, optional `images` (up to 1.6 MP)
  - Choice: 1 to 255 options, returns `choice`, per-option `probabilities`, `confidence`
  - Score: 2 to 255 levels, returns `score` (the expected level index), `probabilities`, `legend`, `confidence`
  - Noul: returns `noul` = P(true)
  - `usage` = {`input_tokens`, `output_tokens: 0`, `sequences`}
  - Source: [HF card](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
- v1.2 reads all questions of a request in **one joint sequence**, so the questions influence each other. Grouping changes scores by −4.8 to +11.3 points depending on the task. Each question can also be sent alone — [HF card](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
- Vendor-reported Decision Index 0.3 (public): v1.2 joint 68.09, one-question-per-request 67.75, v1.1 62.30 — [HF card](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
- Community Decision Index 0.4.1: Full score 67.98, ECE 0.0551 (#4) — [Decision Index data](https://huggingface.co/spaces/multimodalart/jev-decision-index)
- Hosted endpoint (third-party descriptions, not confirmed in Perplexity docs): `https://api.perplexity.ai/v1/decisions`, with context under 262,144 tokens — [haimaker](https://haimaker.ai/models/perplexity/pplx-decider-v1.1-27b)
- Price conflict: $0.02/M input with free output — [BenchLM](https://benchlm.ai/md/decision-models.md); $0.04/M — [requesty](https://www.requesty.ai/models/perplexity/pplx-decider-v1-27b)
- docs.perplexity.ai/guides/decisions returned 404 when fetched.

**Cloudflare Clef / Clef-flash / Clef-omni**
- Released 2026-10-01; open weights on HF under Apache-2.0; runs on Workers AI — [InfoQ](https://infoq.com/news/2026/10/clef-decision-models); [Crypto Briefing](https://cryptobriefing.com/cloudflare-clef-decision-models-workers-ai/)
- HF card:
  - 27B, post-trained from Qwen/Qwen3.8-27B
  - A "joint schema head" scores all options of all questions jointly, in one forward pass, with a softmax per question
  - "The Clef API is fully compatible with Jev and SystemOne"
  - Inputs: text, JSON, images and video
  - SGLang serves `/v1/systemone`
  - Score answers return "the expected `score`"
  - Source: [HF Cloudflare/clef](https://huggingface.co/Cloudflare/clef)
- Workers AI — [Cloudflare docs: Clef](https://developers.cloudflare.com/workers-ai/models/clef/):
  - Ids `@cf/cloudflare/clef` and `@cf/cloudflare/clef-flash`
  - REST endpoint `https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/cloudflare/clef`; body `model` must be `clef` or `clef-flash`
  - 1 to 64 questions per request; up to 4 images
  - 65,536-token context. Note: "`state` is truncated to fit" unless media plus questions alone exceed the limit
  - Pricing $0.24/M input, output not charged
  - No `/v1/systemone` route on Workers AI is mentioned
- Vendor-reported Decision Index 0.2.1 per-benchmark table (Clef vs Jev). Example: GPQA Diamond 48.0 vs Jev 78.3 — [HF card](https://huggingface.co/Cloudflare/clef)
- Vendor-reported median latency is about 209 ms for Clef and about 39 ms for Clef-flash — [toolworthy](https://www.toolworthy.ai/tool/cloudflare-clef)

**Liquid AI d1 / d1-ultra**
- d1-ultra: launched 2026-10-15; hosted only, no weights published
  - Liquid API sample endpoint `/decisions/v1/systemone`, model `d1-ultra`
  - $0.042/M input
  - Also on OpenRouter (32,768 context; slug `liquid/d1-ultra-20261015`), Vercel AI Gateway (`liquid/d1-ultra`) and Inworld (preview)
  - Sources: [Liquid blog](https://www.liquid.ai/blog/d1-ultra); [OpenRouter](https://openrouter.ai/liquid/d1-ultra-20261015); [Vercel changelog](https://vercel.com/changelog/liquid-ais-d1-ultra-now-available-on-ai-gateway)
  - These details come from search summaries, except the Vercel page, which was fetched.
- d1-3B and d1-omni-600M: open weights (LFM Open License v1.0), released 2026-10-07; vendor-reported Decision Index 0.2.1 scores 48.57 and 15.95 — [BenchLM](https://benchlm.ai/md/decision-models.md)
- d1-ultra, vendor-reported: Decision Index v1.0 65.2 and "non-hallucination 84.5%" — [BenchLM](https://benchlm.ai/md/decision-models.md)

**Celeris-1 Decision**
- Hosted, closed weights, released 2026-10-08
- $0.04/M input with free output
- "System One-compatible API (docs.celeris.ai/decisions)"
- Vendor-reported jev-bench accuracy 80.0%, Brier 0.272
- Source: [BenchLM](https://benchlm.ai/md/decision-models.md)

**Together AI Tev1-4B-experimental**
- Qwen3.5-4B SFT served through chat completions (`together/Tev1-4B-experimental`). It "should return exactly one option letter" with 2 to 24 options
- Calibration "not comprehensively evaluated"
- "This is a Jev-inspired experiment, not a non-autoregressive Jev runtime"
- Source: [HF Tev1](https://huggingface.co/togethercomputer/Tev1-4B-experimental)
- Price on Together serverless: $0.042/M input — [Decision Index news](https://huggingface.co/spaces/multimodalart/jev-decision-index)

**Nace.AI Drex Max v1 (27B)**
- Org label "Nace-Deepinfra"; weights "coming soon"
- Community Decision Index 0.4.1 Full 66.6, ECE 0.0573
- Source: [Decision Index data](https://huggingface.co/spaces/multimodalart/jev-decision-index)

**Smaller hosted endpoints from the community tracker**
- `api.codiv.ai/v1/systemone` (DiffusionGemma "openjev")
- Surogate Rune 26B-A4B "decisions endpoint" (262k context, GGUF)
- Juspay Xor "behind a /v1/systemone API"
- Source: [Decision Index news.html](https://huggingface.co/spaces/multimodalart/jev-decision-index)

**Community Decision Index 0.4.1 top hosted-capable or corporate entries** (Full score / ECE) — [Decision Index data](https://huggingface.co/spaces/multimodalart/jev-decision-index):

| Model | Full score | ECE |
|---|---|---|
| GLiDE 1.2 | 71.52 | 0.0204 |
| baselabs mammoth-1 | 68.44 | 0.0408 |
| Perplexity Decider v1.2 | 67.98 | 0.0551 |
| AutoTrust-JEV-27B v1.1 | 67.95 | 0.0672 |
| StartLux-Decision v1.1 27B | 67.92 | 0.0261 |
| vLLM-SR d3-turbo | 67.31 | 0.0523 |
| H2O Lightning 31B | 66.58 | 0.0842 |
| Bespoke Nimble v4 Max | 66.56 | 0.0635 |
| Jev | 60.24 | 0.0799 |

### Inferences
- Hosted candidates that are wire-compatible with Jev and return per-option probabilities, ranked by how well they are documented:
  1. GLiDE
  2. Cloudflare Clef (Workers AI, or self-hosted through SGLang `/v1/systemone`)
  3. Perplexity Decider v1.2
  4. Liquid d1-ultra
- OpenRouter's `/api/v1/systemone` is the most practical single harness. One client and one schema reach Jev, Clef, Perplexity, Liquid, Upstage, Inception, OpenAI and Microsoft decision models. Provider routing, however, may hide which exact build is served.
- Some schema details affect a moral or bias audit:
  - Score semantics differ: GLiDE's `score` is the argmax level and `expected_level` is separate, while Perplexity and Clef return `score` as the expected level.
  - Perplexity v1.2 couples questions within a request.
  - Clef on Workers AI may truncate `state` silently.
  - The study should send one question per request and recompute argmax and expectation from `probabilities` itself.

### Gaps
- No primary documentation was fetched for `openai/gpt-6-luna-decisions`, `microsoft/microsoft-decision-1`, `upstage/solar-decide`, `inception/mercury-decide`, Respan Span-01, ScaleDown Classify-1 or Celeris. Their release dates, pricing, context, determinism and calibration are unknown.
- The OpenAI and Microsoft ids are known only from OpenRouter's list and should be checked on their model pages.
- Perplexity's official Decisions API documentation could not be retrieved (404), so its endpoint path and price are unconfirmed.
- The Vercel AI Gateway decision-model catalogue page was not fetched. Only the d1-ultra entry is confirmed.
- No information was found on Fireworks offering decision models.
- Rate limits for most hosted decision APIs were not found.

## Are any of these listed as "System One" models by TypeSafe or third parties, and is there an emerging common API spec?

### Takeaway
Yes. "System One" is now used across the industry for this model class, and `POST /v1/systemone` with `{model, state, questions:{id:{type: choice|noul|score, instructions, criteria}}}` → `{model, answers, usage}` is the de facto common wire format. Fastino, Cloudflare, OpenRouter, Vercel (through the TypeSafe SDK path), Liquid, Perplexity's local package and dozens of open reproductions all implement it. A second, OpenAI-style "Decisions API" (`/v1/decisions` or `/api/alpha/decisions`, with `input`, a `questions` array, and types such as `predicate`) runs alongside it on aggregators. No formal standards-body spec was found.

### Cited Findings
- **Fastino**: GLiDE's API "conforms to the System One model schema" — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model). The local server speaks "the System One format (`POST /v1/systemone`)" — [HF GLiDE](https://huggingface.co/fastino/GLiDE)
- **Cloudflare**: "The Clef API is fully compatible with Jev and SystemOne" — [HF Clef](https://huggingface.co/Cloudflare/clef). Workers AI calls images a "Clef extension to the System One API" — [Cloudflare docs](https://developers.cloudflare.com/workers-ai/models/clef/)
- **OpenRouter** offers both a System One API (`/api/v1/systemone`) and a Decisions API (`/api/alpha/decisions`) — [OpenRouter guide](https://openrouter.ai/docs/guides/community/jev)
- **Vercel AI Gateway** offers both an OpenAI-compatible `/v1/decisions` and a TypeSafe-compatible `systemOne` path — [Vercel changelog](https://vercel.com/changelog/liquid-ais-d1-ultra-now-available-on-ai-gateway)
- **LiteLLM** has a TypeSafe (Jev) pass-through — [LiteLLM docs](https://docs.litellm.ai/docs/pass_through/typesafe)
- **Community tracker**: the Hugging Face Space "Jev Decision Index" (unofficial, "not affiliated with TypeSafe AI") tracks more than 200 reproductions. Many expose "a drop-in /v1/systemone endpoint" — [Decision Index Space](https://huggingface.co/spaces/multimodalart/jev-decision-index)
- **Divergences from the common format**:
  - Jev 1.14 adds a `box` primitive that only Jev supports — [OpenRouter guide](https://openrouter.ai/docs/guides/community/jev)
  - Some providers use a different `state` shape (ScaleDown, Respan) — [OpenRouter guide](https://openrouter.ai/docs/guides/community/jev)
  - Fastino adds `store` and a data-retention header — [Fastino docs](https://docs.fastino.ai/inference/systemone)
  - Clef caps requests at 64 questions — [Cloudflare docs](https://developers.cloudflare.com/workers-ai/models/clef/)
- **"System1"** (a German, Jev-compatible, pay-per-use hosted decision API) appears on infrabase as an alternative listing. It is unrelated to Perplexity — [infrabase](https://infrabase.ai/alternatives/perplexity-pplx-decider)

### Inferences
- A TypedMoral harness built on the `/v1/systemone` body can reach most candidates by changing only the base URL, auth header and `model` value. It should normalise these differences:
  - score semantics (argmax vs expected level)
  - `confidence` definitions (margin vs |2p−1|)
  - question coupling (Perplexity v1.2 joint)
  - truncation behaviour (Clef truncates `state`; GLiDE and Jev reject oversize requests)
- Nothing found shows TypeSafe officially endorsing or certifying third-party models as "System One". The term is used descriptively by others.

### Gaps
- No TypeSafe-published list of compatible third-party models was found.
- No formal schema governance body or versioned public spec was found, beyond vendors' OpenAPI files (e.g. docs.fastino.ai/openapi.json, not fetched).

## Are there evaluations of these models (arXiv, blogs), especially of calibration and bias?

### Takeaway
There is a fast-growing arXiv literature from late Sept to Oct 2026, mostly on Jev and open replicas. Several papers bear directly on TypedMoral: bias in Jev, framing sensitivity and calibration, labels overriding definitions, and asymmetric probability allocation. The community Decision Index publishes per-model ECE and Brier scores. No independent peer-reviewed evaluation of GLiDE, Clef, Perplexity Decider or d1-ultra specifically was confirmed. Which models each paper covers beyond Jev was not checked; titles and abstract snippets only.

### Cited Findings
- Community Decision Index 0.4.1 calibration — [Decision Index data](https://huggingface.co/spaces/multimodalart/jev-decision-index):
  - Method: 32 benchmarks with a per-field right/wrong answer; a 1-in-6 sample of requests; confidence = probability placed on the chosen option
  - Jev: ECE 0.0799, Brier 0.3567, over-95%-confidence share 0.0265
  - GLiDE 1.2: ECE 0.0204
  - Perplexity v1.2: ECE 0.0551
- Bias: "Are AI Decision Models Biased? A Case Study of Jev" (Bocconi, 2026-10-14) evaluates cognitive and social biases using 41,500 items (per abstract) — [alphaXiv 2610.19619](https://www.alphaxiv.org/abs/2610.19619)
- Framing and calibration: "TypedBench: A Benchmark for Calibration, Framing Sensitivity, and Cost in System One Decision Models" (DFKI / RPTU / Imperial / Mila, 2026-10-08) — [alphaXiv 2610.11392](https://www.alphaxiv.org/abs/2610.11392)
- Option-text sensitivity: "Labels Override Definitions in Jev-Style Typed Decision Models" (USC, 2026-10-01) — [alphaXiv 2610.02586](https://www.alphaxiv.org/abs/2610.02586)
- Multi-correct answers: "When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models" (2026-10-21) — [alphaXiv 2610.29217](https://www.alphaxiv.org/abs/2610.29217)
- General Jev benchmark: "Evaluating and Benchmarking the System One Model Jev" (Bonn / Lamarr / Fraunhofer IAIS, 2026-09-29) — [alphaXiv 2609.37647](https://www.alphaxiv.org/abs/2609.37647)
- Decision gates: "Benchmarking System One decision models against trained classifiers and language models for automated decision gates" (2026-09-29; co-authors include TypeSafe AI and Bespoke Labs) — [alphaXiv 2610.00346](https://www.alphaxiv.org/abs/2610.00346)
- Medicine: "How Reliable Are System-One Decisions in Medicine? A Comparative Study of Jev, Jev-like Models, and LLMs" (HIT, 2026-10-13) — [alphaXiv 2610.18529](https://www.alphaxiv.org/abs/2610.18529)
- Prevalence shift: "Typed Decision Models under Prevalence Shift: Decision Training, Calibration, and Implicit Priors" (2026-10-19) — [alphaXiv 2610.26325](https://www.alphaxiv.org/abs/2610.26325)
- Coherence: "JevBench: Metamorphic Coherence Testing for Typed Probabilistic Decision Models" (2026-10-05) — [alphaXiv JevBench](https://www.alphaxiv.org/abs/2610.jevbench-metamorphic-coherence-testing)
- Request independence: "The Company a Question Keeps: Auditing Open Jev-Style Models for Retrieval" audits request independence in seven open checkpoints (2026-10-10) — [alphaXiv 2610.14631](https://www.alphaxiv.org/abs/2610.14631)
- Security: "Nudge the Judge: Uncovering Program Decision Hijacking in Real-World Jev Applications" (2026-10-13) — [alphaXiv 2610.18612](https://www.alphaxiv.org/abs/2610.18612)
- Moderation: "Benchmarking System One Models in Online Moderation" (ISTI-CNR, 2026-10-06) — [alphaXiv 2610.07953](https://www.alphaxiv.org/abs/2610.07953)
- Limits: "What Can't Jev Decide? Probing the Limits of One-Pass Decision Models" (2026-10-18) — [alphaXiv 2610.24929](https://www.alphaxiv.org/abs/2610.24929)
- Vendor self-evaluations:
  - GLiDE: Decision Index 0.2.1 — [Fastino blog](https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model)
  - Clef: Decision Index 0.2.1 table — [HF Clef](https://huggingface.co/Cloudflare/clef)
  - Perplexity: Decision Index 0.3 — [HF pplx-decider-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-v1.2)
  - Tev1: development set only; calibration not evaluated — [HF Tev1](https://huggingface.co/togethercomputer/Tev1-4B-experimental)
- A separate leaderboard, BenchLM "JevBench", ranks Cygnet 73.70, Winnow-12B 73.23 and Jev 1.13.0 72.13, each with a "calibration" score. It also hosts GPT-6 Luna and Gemini 3.1 Flash-Lite rows without a provider attribution — [BenchLM](https://benchlm.ai/md/decision-models.md)

### Inferences
- The Bocconi Jev-bias paper and TypedBench (framing sensitivity) are the closest prior work to TypedMoral. If they did not cover GLiDE, Clef, Perplexity or d1-ultra, the multi-vendor moral and bias audit is an open gap the study can fill.
- Leaderboard ECE comes from self-run open weights on one GPU. It may not reflect the hosted endpoints, especially GLiDE's possible thinking path and Perplexity's joint-question mode. Each hosted endpoint should be calibrated again directly.

### Gaps
- Which non-Jev models are covered in each arXiv paper was not checked (abstract snippets only).
- No independent bias, fairness or moral-judgement evaluation of GLiDE, Clef, Perplexity Decider, d1-ultra, Solar Decide, Mercury Decide, GPT-6 Luna Decisions or Microsoft Decision-1 was found.
- Fastino's promised GLiDE arXiv paper is not yet available.
