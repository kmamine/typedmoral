# Model properties from public sources

Checked 2026-12-01 from makers' pages, model cards, Hugging Face metadata, OpenRouter's catalogue and independent evaluations. Every fact has a source in the sections below. "Not disclosed" means no source was found. Vendor numbers are vendor claims.

## 1. Summary table: typed models

| Model | Maker | Released | Parameters | Base model / architecture | Weights public? | Context as served | Training data documented |
|---|---|---|---|---|---|---|---|
| Jev-1.14 | TypeSafe | 14 Oct 2026 | not disclosed | not disclosed | no | 262k on OpenRouter (TypeSafe default 64k per request, 32k per question) | no ("RLCD", not customer data) |
| Gemini-Decision-1 | Google | 11 Nov 2026 | not disclosed | "Gemini's native multimodal architecture" | no | 262k | no |
| GPT-6-Luna | OpenAI | beta 6 Oct 2026 (secondary sources) | not disclosed | the general GPT-6 Luna model through the Decisions API | no | 1.05M | no |
| Microsoft-Decision-1.1 | Microsoft | 17 Nov 2026 (GA) | not stated | Gemma 4 26B-A4B (mixture of experts) | no | 32k | "hundreds of synthetic and licensed datasets", unnamed |
| Microsoft-Decision-1 | Microsoft | 9 Oct 2026 | about 9B | Qwen3.5-9B; "weights are updated continually" | no | 32k | no |
| Liquid-d1.2-ultra | Liquid AI | 16 Nov 2026 | not disclosed | "a larger open-weight model" (said of d1-ultra) | no | 65k per question | no |
| Liquid-d1.3-ultra | Liquid AI | listed 30 Nov 2026 | not disclosed | no documentation from Liquid | no | as d1.2-ultra | no |
| Perplexity-Decider-1.2 | Perplexity | build 16 Oct 2026 | 27B (HF metadata: 26B) | Qwen3.8-27B + 255-row decision head | yes, Apache-2.0 | 262k (trained up to about 32k) | tasksource, Decision Index train splits, "other decision data" |
| Mammoth-27B (= baseten/mammoth-1) | Baseten (Base Labs) | 21 Oct 2026 | 27.36B incl. vision | full fine-tune of Qwen3.5-27B, block-bidirectional attention, softmax over option-letter logits | yes, MIT + Apache-2.0 | 16k | 6.21M examples: 58% synthetic, 16% safety and abstention, 16% judging, 9.5% public (86 unnamed datasets, a third with human-vote soft labels) |
| Bison-1 | Baseten | 20 Nov 2026 | 31.27B | Gemma 4 31B IT (dense) | yes | 135k on OpenRouter | 6.71M examples (Mix 12), "including public benchmark sets" |
| Elephant-1 | Baseten | 21 Oct 2026 | 9.41B | Qwen3.5-9B, same design as Mammoth | yes | 16k | as Mammoth (Mix 8) |
| Groundhog-1 | Baseten | 20 Nov 2026 | 25.81B, about 4B active | Gemma 4 26B-A4B IT | yes | 16k on OpenRouter | as Bison (Mix 12) |
| Joey-1 | Baseten | 29 Oct 2026 | 2.72B | Qwen3.5-2B | yes | 16k | as Mammoth (Mix 8) |
| Clef-Flash | Cloudflare | 1 Oct 2026 | 9B | Qwen3.5-9B + joint schema head (blog: frozen backbone with LoRA) | yes, Apache-2.0 | 24,576 | internal synthetic data |
| d3-edge | vLLM Semantic Router team | 11 Oct 2026 | 0.59B (0.49B text) | pruned d3-lite (Qwen3.5-0.8B, 12 of 24 text layers) | yes, Apache-2.0 | not stated | no (only "trained on AMD MI325X") |
| d3-lite | same | 11 Oct 2026 | 0.85B (0.75B text) | Qwen3.5-0.8B | yes | not stated | no |
| d3-nano | same | 11 Oct 2026 | 2.21B (1.88B text) | Qwen3.5-2B | yes | not stated | no |
| d3-mini | same | 11 Oct 2026 | 4.54B (4.21B text) | Qwen3.5-4B | yes | not stated | no |
| d3-flash | same | 11 Oct 2026 | 8.39B (7.94B text) | Qwen3.5-9B | yes | not stated | no |
| Laya-TD | Convai Innovations | 18 Sep 2026 (pinned rev. 3 Oct) | 421.3M | ModernBERT-large + decision head, fine-tuned from Laya | yes, Apache-2.0 | 1,024 | LocalLLaMA/typed-decisions train split; labels from a ~4B LLM teacher |
| Laya-EN | Convai Innovations | 18 Sep 2026 | 421.3M | ModernBERT-large + decision head | yes, Apache-2.0 | 512 | maker blog: human-labelled public data (content safety, jailbreak, helpfulness ratings) |
| Laya-ML | Convai Innovations | 19 Sep 2026 | 321.9M | mmBERT-base + decision head | yes, Apache-2.0 | 1,024 (up to 8,192) | no |
| OpenJev-DeBERTa | Mithril / Kotoba Labs | 18 Sep 2026 | 434.0M encoder + 3.1M head = 437.2M | DeBERTa-v3-large | yes, Apache-2.0 | 512 (256 for the text) | banking77, SST-5, BoolQ gold labels only |
| JevStyle-0.8B | Chaoliang Yan (independent) | 24 Sep 2026 | 752.4M | Qwen3.5-0.8B, full fine-tune, scored by yes/no logits | yes, Apache-2.0 | 25,600 | 321,756 rows incl. 27,300 synthetic items labelled by Claude; "no output of Jev" |
| GLiClass-Edge | Knowledgator | 16 Oct 2026 | 439.8M | GLiClass on DeBERTa-v3-large, MLP scorer + learned calibrator | yes, Apache-2.0 | no hard limit stated | recast classification, NLI, QA, moderation, judging and reasoning data |

No source documents training for moral, ethical or values judgments for any of the 25 typed models.

## 2. Findings that affect the paper

1. **Many "hosted" models are open-weights.** Perplexity-Decider-1.2, all five Baseten models and Clef-Flash publish weights on Hugging Face. The paper says the hosted models' "weights, sizes and training data are not public"; this holds only for Jev, Gemini, GPT-6-Luna, both Liquid models and (for weights) both Microsoft models.
2. **Sizes are now known for 9 of the 14 hosted models.** Joey-1, the one hosted model that carries no signal in the preview analysis, is a 2.7B Qwen3.5-2B fine-tune. Every hosted model of known size that carries signal is at least 9B, or a 26B mixture of experts with about 4B active. This matches the step between 2.2B and 4.5B in the d3 family, now across makers. The size section can be extended (owner decision).
3. **Mammoth-27B is baseten/mammoth-1.** Baseten's library page for mammoth-1 gives the endpoint name we used, `decision-models/baseten-mammoth-27b-latest`, and 27B is confirmed by four sources and the weights (27.36B with the vision encoder).
4. **Typed models are not independent of generative models.** Most are fine-tuned generative backbones (Qwen3.5, Qwen3.8, Gemma 4) with a readout instead of text generation, and several learned from LLM-written labels (JevStyle: Claude and GPT; Laya-TD: a ~4B teacher; Mammoth family: data generated by DeepSeek V4-Pro or GLM-5.3 and labelled by a judge panel). This supports the paper's position that "System One" names the interface, not a kind of model.
5. **Size corrections.** JevStyle-0.8B has 752M parameters. OpenJev-DeBERTa has 437M with its head (434M encoder). The d3 sizes include image encoders; text-only sizes are 0.49, 0.75, 1.88, 4.21 and 7.94B. Qwen3-0.6B has 752M parameters in its weights (0.6B is the nominal name).
6. **d3-edge is a pruned d3-lite**, not a separate fine-tune: same base, half the text layers.
7. **Microsoft-Decision-1's weights "are updated continually".** The dated build we pinned may not fix the weights.
8. **Gemini-Decision-1 clips yes/no probabilities to 0.01 to 0.99.** This affects only the yes/no format and only slightly.
9. **GPT-6-Luna is a general model that supports reasoning.** Our cache shows 0 output tokens and no reasoning tokens on every answered call, so there is no sign that it reasons at the Decisions endpoint.
10. **No problems with input length.** Our longest prompt to any hosted model was 956 tokens. Clef-Flash (Workers AI truncates text at about 2K tokens) and the 16k Baseten models were never near their limits.
11. **Qwen3.6-35B-A3B was not pinned to a repository revision**, and its chat template changed on 7 Nov 2026. Our cache records the template hash used (`139397e9`) and the configuration hash (`c1ece4bd`), so the runs are identified, but the paper should name the template hash.
12. **Calibration claims.** Vendors that claim calibration with numbers: Liquid (calibration error 0.8 against 2.7 for Jev-1.14), Perplexity (fitted temperature 1.382; ECE about 0.05 on held-out data), Bison-1 (Brier 0.14 on the Artificial Analysis index). Microsoft's own documentation says to use scores for ordering, not as calibrated ratings, and that wording and order change scores. OpenAI makes no claim. Laya-TD, Laya-EN and Laya-ML cards say they ship over-confident or uncalibrated.
13. **Benchmarks that use LLM labels.** The ECE and Brier numbers on the d3 repositories and the LocalLLaMA/typed-decisions set are scored against a ~4B teacher model's labels, not human judgments.

## 3. Comparison models

| Model | Parameters | Notes |
|---|---|---|
| Qwen3-4B-Instruct-2507 (label-probability baseline) | 4.02B | non-thinking only; 262k context; Apache-2.0; recommended sampling T 0.7, top-p 0.8, top-k 20 |
| Qwen3-0.6B | 0.75B in weights (0.6B nominal, 0.44B non-embedding) | thinking switchable; 32k context; non-thinking sampling T 0.7, top-p 0.8, top-k 20 |
| Qwen3.6-35B-A3B | 35B total, 3B active (35.95B in weights incl. vision) | 256 experts, 8 routed + 1 shared; thinking on by default; released 15 Apr 2026; non-thinking sampling T 0.7, top-p 0.8, top-k 20, presence penalty 1.5; thinking T 1.0, top-p 0.95, top-k 20, presence penalty 1.5 |

## 4. Sources

**OpenRouter.**
- Catalogue: https://openrouter.ai/api/v1/models?output_modalities=decisions
- Model pages: https://openrouter.ai/{slug}. These embed Artificial Analysis data and provider data policies.
- Decisions guide: https://openrouter.ai/docs/guides/features/decisions

**Artificial Analysis Decision Index.** https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index

**TypeSafe (Jev).**
- https://docs.typesafe.ai/models
- https://docs.typesafe.ai/concepts/system-one
- https://openrouter.ai/blog/insights/what-is-jev/

**Google.**
- https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/
- https://aistudio.google.com/docs/decisions-api

**OpenAI.**
- https://developers.openai.com/api/docs/guides/decisions
- https://developers.openai.com/api/docs/models/gpt-6-luna

**Microsoft.**
- https://commandline.microsoft.com/microsoft-decision-1-model-foundry/
- https://commandline.microsoft.com/microsoft-decision-model-ga/
- https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision

**Liquid AI.**
- https://www.liquid.ai/blog/d1-2
- https://www.liquid.ai/blog/d1-ultra
- https://docs.liquid.ai/lfm/models/d1

**Perplexity.** https://huggingface.co/perplexity-ai/pplx-decider-v1.2

**Baseten.**
- Model cards: https://huggingface.co/baselabs/{mammoth-1,bison-1,elephant-1,groundhog-1,joey-1}
- https://labs.baseten.co/articles/mammoth-1-and-elephant-1-frontier-decision-models
- https://labs.baseten.co/articles/bison-1-and-groundhog-1-frontier-american-backbone-decision-models
- https://www.baseten.co/library/mammoth-1/

**Cloudflare.**
- https://huggingface.co/Cloudflare/clef-flash
- https://blog.cloudflare.com/clef-decision-models
- https://developers.cloudflare.com/workers-ai/models/clef-flash/

**d3 family.**
- https://huggingface.co/vllm-sr/{d3-edge,d3-lite,d3-nano,d3-mini,d3-flash}, including MODEL_MANIFEST.json and config.json at the pinned revisions
- https://github.com/vllm-project/semantic-router/blob/main/website/docs/model-runtime/supported-models/decision-3/overview.md

**Small open models.** Model cards and the Hugging Face API at the pinned revisions:
- https://huggingface.co/convaiinnovations/laya-typed-decisions
- https://huggingface.co/convaiinnovations/laya
- https://huggingface.co/convaiinnovations/laya-multilingual
- https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large
- https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3
- https://huggingface.co/datasets/chaoliangUNSW/MacJev-0.8B-Decision-Data
- https://huggingface.co/knowledgator/gliclass-v4-edge

**Training corpora.**
- https://huggingface.co/datasets/LocalLLaMA/typed-decisions

**Qwen.** Model cards and the Hugging Face API:
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/Qwen/Qwen3-0.6B
- https://huggingface.co/Qwen/Qwen3.6-35B-A3B
