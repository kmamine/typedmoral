# Open-weights typed-decision ("System One", Jev-like) models for local auditing in TypedMoral

Research date: 2026-10-24. Sources are Hugging Face model cards (read through the HF MCP `hf_fs cat`), HF repo metadata (`hub_repo_details`), HF paper metadata, and one alphaXiv paper report. Nearly every number is self-reported by the model's author. Download counts are the figures HF displayed on 2026-10-24, which is normally a rolling 30-day count. No weights were downloaded. All VRAM figures are **my estimates**: fp16 ≈ 2 bytes per parameter, 4-bit ≈ 0.55–0.6 bytes per parameter, plus activations and KV cache. None was measured.

## What open typed-decision models exist beyond the ones already known (verify and extend)

### Takeaway
The seven models from the earlier notes all exist, and their key facts check out. The field has since grown to dozens of repos. On top of the known set, the serious, documented candidates are Kev-4B, Jev-Style-0.8B-Decision-v3, OpenThai-SystemOne (0.8B), Jeff-1.0 (from arXiv 2610.17205), Open-Jev-9B, autotrust JEV-9B/27B (distilled from Jev), NeoHorse-Jev-4B, kenning-large, pngwn's system-one Qwen3.5-4B scorer, heman10x's OpenJev "Verdict" (151M) and Jev-Omni (12B). Only models at or below about 1B parameters run comfortably in fp16 on a 4 GB GPU. All the 4B–12B models need about 16 GB or more as published.

### Cited Findings
**Verification of the previously known models (HF metadata, 2026-10-24)**
- `convaiinnovations/laya`: 421.3M parameters, Apache-2.0, 55.0K downloads, 5,803 likes, linked from more than 75 Spaces (including JevBench, S1MB-leaderboard and typed-decision-leaderboard) — [HF](https://huggingface.co/convaiinnovations/laya)
- `convaiinnovations/laya-multilingual`: 321.9M, Apache-2.0, 14.5K downloads, 405 likes — [HF](https://huggingface.co/convaiinnovations/laya-multilingual)
- `convaiinnovations/laya-typed-decisions`: 421.3M, Apache-2.0, 3.6K downloads, 166 likes. Community conversions exist in GGUF (`mys/laya-typed-decisions-GGUF`, 1,258 downloads), ONNX (`onnx-community/laya-typed-decisions-ONNX`), MXFP8/MXFP4 and CoreML — [HF](https://huggingface.co/convaiinnovations/laya-typed-decisions); HF search
- `ashurath/sys1-fast-encoder-v2`: 22.7M, BERT, Apache-2.0, **16 downloads** — [HF](https://huggingface.co/ashurath/sys1-fast-encoder-v2)
- `sulabhkatiyar/sys1-nano`: 32.3M, library `sysone`, MIT, **10 downloads**. A `sys1-micro` sibling has 13 downloads. The card says it was trained on "2,520,976 states / 3,739,677 questions" but does not name the source. Context is 2,048 tokens (4,096 optional), and `AutoModel` is unsupported — [HF](https://huggingface.co/sulabhkatiyar/sys1-nano)
- `com-kotobalabs/open-jev-deberta-v3-large`: 434.0M, DeBERTa-v2, Apache-2.0, 4.0K downloads, 74 likes, with a live HF inference provider. Datasets: Banking77, SST-5, BoolQ — [HF](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large)
- `yunqu/mentat-sys1-v0.3`: a PEFT LoRA on Qwen3.5-4B, Apache-2.0, 5 likes, **0 downloads shown**, from team THU-IDM. Context is 16K. Results reported: Intern-Decision 89.59% (against Jev's 88.74%), JevBench public 204/231 (against 199), typed-decisions Brier 0.054 (against 0.148), and Decision Index 52.07 (against Jev's 57.91). The Jev figures are cited from StartLux. Inference is `infer.py` with the base pinned to Qwen3.5-4B revision `851bf6e8…` and needs a CUDA GPU. The card does not state its training data — [HF](https://huggingface.co/yunqu/mentat-sys1-v0.3)

**New candidates (selected from HF searches for "typed decisions", "system one", "jev", "sys1", "noul", "laya" and "rlcd")**

| Repo | Base / params | Licence | Inference | Types / limits | Context | Downloads (likes) |
|---|---|---|---|---|---|---|
| `jaredpalmer/kev-4b` | LoRA r16 + pointer head on Qwen3.5-4B-Base (33.8M trained) | Apache-2.0 | `github.com/jaredpalmer/kev`, `python -m kev.serve`. Implements TypeSafe `POST /v1/systemone`, so `typesafe_sdk` works unchanged | choice 1–255, score 1–255 levels, noul | serves 65,536-token states; validated to 8,192 | 27.9K (157) |
| `chaoliangUNSW/Jev-Style-0.8B-Decision-v3` (+ `-GGUF`, `-MLX`) | Qwen3.5-0.8B, full fine-tune (752M text params) | Apache-2.0 | `pip install "jev-style[torch]"`, `JevStyle.from_pretrained(...)`. The GGUF build needs a custom `jev-score` llama.cpp scorer, and serves a systemone-compatible API | noul/choice/score; no letter cap (tested with 77 options); many questions per state | 25,600 tokens | GGUF 8,166 (22); 2B v1 GGUF 13,578 (27) |
| `iapp/OpenThai-SystemOne` (+ Ollama/GGUF/MLX) | Qwen3.5-0.8B-Base, Thai-CPT, 256-slot head | Apache-2.0 | `pip install openthai-systemone`; `AutoModel` with `trust_remote_code`; a TypeSafe-compatible server; Ollama ≥0.35 `/v1/systemone` | choice up to 255 (26 through Ollama), score 2–10, noul, abstain slot | backbone 262k (working limit not stated) | 7,667 (37) |
| `jgeuter/Jeff-1.0-Qwen-4B` (also Medium 12B, Qwen-27B, Large 31B) | Qwen3.5-4B instruct + merged LoRA r32 + decision head | **CC-BY-NC-4.0** | Docker serving code `github.com/j-geuter/Jeff` v1.1.1 in TypeSafe System One format; ≥16 GB GPU | choice 2–16, yes/no, score 2–16 | 8,192 | 656 (1); Large 1,214 |
| `ZefanCai/Open-Jev-9B` | LoRA r8 + scalar head on Qwen3.5-9B | Apache-2.0 | `github.com/Zefan-Cai/Open-Jev`, `python -m jev.server`, `/v1/systemone` | choice/noul/score | 4,096 per candidate | not shown (52 likes) |
| `autotrust/JEV-9B` (also JEV-27B, JEV-35B, JEV-27B-VL, AutoTrust-JEV-27B-v1.1) | Qwen3.5-9B + 40.2M-param System-1 block ("Blocks of Experts") | Apache-2.0 | vLLM, `/v1/decide`; also does text generation (System 2) and images | noul, choice 2–16, score 0–5 | not checked | 563.7K (94); JEV-27B-VL 2.23M (1,181) |
| `TokenRhythm/NeoHorse-Jev-4B` | fine-tune of NeoHorse-1-4B | Apache-2.0 | vLLM, SGLang, or a native Python/CLI/HTTP runtime | Choice, Noul, Score; optional image | not checked | 2,992 (29) |
| `pngwn/system-one-qwen3.5-4b-scorer` | LoRA r16 + scalar head on Qwen3.5-4B-Base (30.5M trained) | **CC-BY-NC-4.0** | PEFT plus `system_one.py` in the repo | yes/no, choice, score | max_len 384 in training | 331 (21) |
| `systemonedev/kenning-large-v0.6` | `tasksource/ModernBERT-large-nli` cross-encoder | Apache-2.0 | `pip install "systemone-client[local]"`, `Kenning.from_pretrained`; `/v1/systemone` service | noul, choice, score; per-type temperatures | 2,048 per (state, answer) pair | 68 |
| `heman10x/rlcd-modernbert-151m` ("OpenJev Verdict") | ModernBERT-base (gliclass-modern-base-v2.0), 151.4M | Apache-2.0 | `github.com/Heman10x-NGU/Verdict-open-jev`, `from rlcd import DecisionEngine`; ONNX; WebGPU | choice with 24 options + 1 abstain slot; binary; ordinal | not stated | 27,929 (39) |
| `RazvanManolache/raz-systemone-nli-xsmall-openjev` | DeBERTa-v3-xsmall NLI cross-encoder, 71M | MIT | `AutoModelForSequenceClassification` (entailment per answer) or the `raz` tool | answers scored as hypotheses | not stated | 43 |
| `akhilaaa3/Jev-Omni` | Gemma 4 12B IT | Apache-2.0 | `jev_omni.load_jev_omni()`; CUDA; FP32 ≈ 50 GB | ≤20 options recommended (256-option head); text, image, audio, video | ~2k tested | 5,775 (428) |

Sources: [kev-4b](https://huggingface.co/jaredpalmer/kev-4b); [Jev-Style v3](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3); [Jev-Style v3 GGUF](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF); [OpenThai-SystemOne](https://huggingface.co/iapp/OpenThai-SystemOne); [Jeff-1.0-Qwen-4B](https://huggingface.co/jgeuter/Jeff-1.0-Qwen-4B); [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B); [JEV-9B](https://huggingface.co/autotrust/JEV-9B); [NeoHorse-Jev-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B); [pngwn scorer](https://huggingface.co/pngwn/system-one-qwen3.5-4b-scorer); [kenning-large-v0.6](https://huggingface.co/systemonedev/kenning-large-v0.6); [heman10x Verdict](https://huggingface.co/heman10x/rlcd-modernbert-151m); [raz xsmall](https://huggingface.co/RazvanManolache/raz-systemone-nli-xsmall-openjev); [Jev-Omni](https://huggingface.co/akhilaaa3/Jev-Omni)

**Reported benchmark numbers for the new candidates (all self-reported)**
- Kev-4B on held-out/out-of-domain data: transfer-v4 test, a locked suite of 656 questions from six never-trained public sources, accuracy 0.838 and Brier 0.224. breadth-v1 test (14 held-out public datasets) 0.690. hard-v1 0.803. devtools-v1 0.756. It uses a single temperature, T = 2.41 — [kev-4b](https://huggingface.co/jaredpalmer/kev-4b)
- NeoHorse's comparison table (TokenRhythm's own evaluation): JevBench Open-Jev-9B 77.13, NeoHorse-Jev-4B 75.73, Kev-4B 73.71, Laya English 55.82. Six-group average: NeoHorse 77.70, Open-Jev-9B 75.67, Kev-4B 74.25, Laya English 58.24 — [NeoHorse-Jev-4B](https://huggingface.co/TokenRhythm/NeoHorse-Jev-4B)
- Jev-Style v3 (0.8B): JevBench v1.4.1 public, zero-shot, 64.1% (148/231, CI 57.7–70.0) against Laya's 58.4%. Typed-decisions 79.2% against laya-typed-decisions' 76.6%, with Brier against soft labels 0.046 against 0.061. Banking77 68.2%. 98.3% on 1,280 items of 24K tokens. The card states that "Jev (API) has higher accuracy than v3 on each of these sets where its accuracy is published" — [Jev-Style v3](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3)
- Jeff-1.0-Qwen-4B: OpenDecisions Capability 68.0 (the zero-shot Qwen letter readout scores 63.6; Jev 1.13 scores 80.1). Seven public held-out sets: macro accuracy 85.0% against Jev's 88.0%, and ECE 0.080 against Jev's 0.066. In the paper, Jeff-Large (Gemma 4 31B) scores 84.4 on OpenDecisions and 81.5 on JevBench v1.7, ahead of Jev — [Jeff-1.0-Qwen-4B](https://huggingface.co/jgeuter/Jeff-1.0-Qwen-4B); [arXiv 2610.17205](https://huggingface.co/papers/2610.17205)
- Open-Jev-9B on its own release-v2 splits: test hard accuracy 97.54% and ECE 0.0077. OOD hard accuracy 91.97% and ECE 0.037. "No full-data baseline was evaluated" — [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B)
- JEV-9B: mean KL to Jev 1.13's distributions ≈ 0.019, choice agreement with Jev 90.2%, ECE 0.0007 (against Jev targets), and 90% of the teacher's accuracy on an independent 16-option benchmark with human gold labels — [JEV-9B](https://huggingface.co/autotrust/JEV-9B)
- pngwn scorer on its own test set (n = 576): accuracy 0.707 and ECE 0.044 after T = 1.75; the raw head has ECE 0.135 — [pngwn scorer](https://huggingface.co/pngwn/system-one-qwen3.5-4b-scorer)
- kenning-large-v0.6: in-distribution 0.905 accuracy with ECE 0.006. On out-of-domain suites, Brier 0.214 and ECE 0.179 — [kenning](https://huggingface.co/systemonedev/kenning-large-v0.6)
- OpenJev Verdict (151M): 95.0% top-1 on its own 1,000-case, 5-candidate test, with ECE 3.35%. Evaluated on Banking77 and CLINC150 OOS only — [heman10x](https://huggingface.co/heman10x/rlcd-modernbert-151m)
- Jev-Omni: JevBench 86.15% (matched 195 groups / 231), DecisionBench Medium 87.57%, ECE 0.040 — [Jev-Omni](https://huggingface.co/akhilaaa3/Jev-Omni)
- An independent answer-verification board (2,018 items, "is the answer factually correct" noul) ranks Jev first (AUC 0.735), tied with ZTC-Judge-27B. It places laya-typed-decisions at 0.514 and laya-multilingual at 0.480, both below a content-blind length/format baseline of 0.622, and the pngwn 4B at 0.610 — [typed-decision-leaderboard Space](https://huggingface.co/spaces/mayafree/typed-decision-leaderboard)

**Known issues (beyond those already in the earlier notes)**
- Laya typed-decisions reproduction (arXiv 2609.33843, independent): it reproduces accuracy (0.767 against 0.766), but soft accuracy comes out at 0.509 against the 0.471 reported. The shipped checkpoint is **under-confident** (mean confidence 0.553 against accuracy 0.767, a gap of −0.214). A single fitted temperature, T = 0.469, cuts held-out ECE from 0.204 to 0.037. A confidence gate chosen for 10% error gave 14.0% error on held-out data. Permuting option order changes 6.75% of predictions. One security decision had confidence 1.0 while disagreeing with a unanimous teacher label — [alphaXiv 2609.33843](https://www.alphaxiv.org/abs/2609.33843)
- Laya card: high-cardinality choices are weak (Banking77 0.425). Score is "the weakest primitive" (SST-5 0.372). Accuracy beyond about 4,000 tokens varies. `act_probability` carries no usable signal — [Laya README](https://huggingface.co/convaiinnovations/laya/raw/main/README.md)
- Kev-4B is English-only, needs `KEV_DATE_FACTS=1` for day-precision dates, and is weak on knowledge-heavy exams — [kev-4b](https://huggingface.co/jaredpalmer/kev-4b)
- Jeff-4B allows at most 16 options and refuses inputs over 8,192 tokens — [Jeff](https://huggingface.co/jgeuter/Jeff-1.0-Qwen-4B)
- pngwn scorer: trained with an option cap of 16 but evaluated uncapped, and ticket queue accuracy is 0.234. It truncates at 384 tokens — [pngwn](https://huggingface.co/pngwn/system-one-qwen3.5-4b-scorer)
- OpenThai-SystemOne through Ollama does not use the 256-slot head. It reads the letters A–Z, so it is capped at 26 options and is a differently fine-tuned v0.3 build — [OpenThai](https://huggingface.co/iapp/OpenThai-SystemOne)
- Generic `AutoPeftModel` or chat inference does **not** reproduce the decision head for Open-Jev-9B, Jev-Style GGUF, Jeff or mentat. Each needs its maker's loader — the respective cards above.

### Inferences
- **4 GB GPU feasibility (my estimates, not measured):**
  - **fp16 is comfortable** for sys1-fast-encoder-v2 (~0.05 GB), sys1-nano (~0.07 GB), raz xsmall (~0.15 GB), Verdict-151M (~0.3 GB), laya-multilingual (~0.65 GB), laya / laya-typed-decisions (~0.85 GB), open-jev-deberta (~0.87 GB) and kenning-large (~0.8 GB).
  - **fp16 or 4-bit looks feasible** for Jev-Style v3 0.8B (1.50 GB bf16, 0.53 GB Q4_K_M, as published) and OpenThai-SystemOne 0.8B (~1.6 GB fp16; Q4_K_M via Ollama). Long contexts would add KV cache, though Qwen3.5's hybrid DeltaNet design should keep it smaller.
  - **Does not fit as published:** all models of 4B and up. Kev-4B and Jeff-4B state about 16 GB; a 4B model in fp16 is ~8.4 GB. 4-bit 4B weights (~2.5–3 GB) might squeeze in, but none of these repos ships or validates a 4-bit build of the decision head. Quantising would also confound a calibration audit.
  - **Out of reach:** 9B and larger (JEV-9B weights are 18 GB) and Jev-Omni (FP32 ≈ 50 GB).
- Download counts are an unreliable popularity signal. The autotrust JEV-* repos and four `JackKozmo29/*-jev-style-1.5b` repos (each about 65–67K downloads with 1 like) show download-to-like ratios that suggest automated pulls. I did not inspect the JackKozmo29 repos. Likes and linked Spaces (Laya, Kev, open-jev) are better maturity signals.

### Gaps
- I did not read the cards for NeoHorse's training data, the OpenThai evaluation section, `jev-style` v1/v2, `Mapika/decider-2b`, `bespokelabs/Bespoke-Nimble-9B`, `FINAL-Bench/ZTC-Judge-4B`, `openjev/openjev`, `AlexWortega/openjev`, `apus-ailab/APUS-OpenJev-v1`, `wfzyx/von`, `Contrastive-LM/CLM-v0.1-8B`, `chaoliangUNSW` 2B v1/v2, `SnowGemma/Qwen3.5-0.8B-Typed-Decisions`, `dwidlee/systemone-lite-0.5b`, `kaivoss/system-one-270m`, `rony/gemma3-270m-typed-decisions` or `oomu/OOMU-SystemOne-0.6B-GGUF`. All appear in HF searches or on the leaderboard and are unverified.
- Several 2026 papers named in HF paper search may release models, but I read only their titles: AnyJev Technical Report (2610.00831), LLM-as-Jev (2610.02076), Intern-Decision (2610.22131), SanSi (2610.07730), Jeva (2610.18773), General Decision Models (2610.03935), PACT (2609.35865), MetaEncoder (2610.11316), LAVOIR (2609.30706), StartLux-Decision (2610.17309), and calibrated System One models from biomedical sentence encoders (2610.02486).
- There are no measured VRAM figures for any model on a 4 GB card.

## Which models are trained on human labels and which on teacher-LLM labels?

### Takeaway
There are three groups:
- **Distilled from Jev itself:** autotrust JEV-*.
- **Trained on frontier-teacher distributions** from LocalLLaMA/typed-decisions: laya-typed-decisions, and partly Jev-Style v3.
- **Trained mainly on public datasets with native human or programmatic labels:** open-jev-deberta, Kev-4B, kenning, OpenJev Verdict, the pngwn scorer and OpenThai-SystemOne. Several of these still mix in small amounts of LLM-written or LLM-filtered data.

For the base Laya checkpoints, sys1-nano, mentat and Jev-Omni, the label source is not documented.

### Cited Findings
**Distilled from Jev (teacher = TypeSafe Jev 1.13)**
- autotrust JEV-9B is a "student of TypeSafe Jev 1.13", trained on `SargeDev/jev-distill-corpus-v3`. Of its 29,955 test rows, 25,376 are "labelled with TypeSafe Jev 1.13's own output distributions", 2,319 carry Open-Jev programmatic labels and 2,260 are placeholders. Its "fidelity extends to the teacher's mistakes" — [JEV-9B](https://huggingface.co/autotrust/JEV-9B)

**Teacher-LLM labels (typed-decisions benchmark)**
- The typed-decisions benchmark's labels "are derived from three samples of a teacher model", so accuracy on it "measures agreement with this synthetic teacher, not independently verified real-world correctness". laya-typed-decisions was fine-tuned on its 1,200 training cases — [alphaXiv 2609.33843](https://www.alphaxiv.org/abs/2609.33843); [laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions)
- Jev-Style v3 trained on the same typed-decisions split and on "teacher data" for jailbreak and toxicity, plus "teacher-written" routing data, alongside public sets (CLINC150/HWU64, civil_comments, MASSIVE in 14 locales). It reports typed-decisions results as "teacher agreement" — [Jev-Style v3](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3)
- sys1-fast-encoder-v2 trained on public HF datasets plus the train splits of `Luni/laya-jev-benchmark` (from the earlier notes; I did not check how that benchmark is labelled) — [sys1-fast-encoder-v2](https://huggingface.co/ashurath/sys1-fast-encoder-v2)

**Mostly human or programmatic gold labels**
- open-jev-deberta: gold labels from Banking77, SST-5 and BoolQ — [open-jev](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large)
- Kev-4B: 10,000 records from ten public classification datasets "with their native labels", generated policy and rule records with "labels computed by code", and developer-tooling sets "each with its dataset's own labels". CFPB complaint labels were "kept where two open-weight teachers agreed with the consumer's own filing" (a teacher filter on human labels). "No output of Jev … was used" — [kev-4b](https://huggingface.co/jaredpalmer/kev-4b)
- kenning-large-v0.6: public datasets (MNLI, CLINC-OOS, amazon_polarity, civil_comments, HelpSteer2, jailbreak and prompt-injection sets, ROPES) and rule-generated records with exact labels. About 4,778 rows are synthetic, "written by Qwen/Qwen2.5-7B-Instruct from labelled scenarios" — [kenning](https://huggingface.co/systemonedev/kenning-large-v0.6)
- pngwn scorer: `pngwn/system-one-decisions`, 12,913 questions across 9 public task families (ag_news, banking77, go_emotions, tickets, MMLU, yelp) — [pngwn](https://huggingface.co/pngwn/system-one-qwen3.5-4b-scorer)
- OpenThai-SystemOne: "~2–3M decision examples converted from public Thai/English classification, NLI, QA, rating, agent and tool-selection datasets plus synthetic Thai/English decision tasks" — [OpenThai](https://huggingface.co/iapp/OpenThai-SystemOne)
- OpenJev Verdict: Banking77 and CLINC150 OOS — [heman10x](https://huggingface.co/heman10x/rlcd-modernbert-151m)
- Open-Jev-9B: the frozen `release-v2` split of 80,816 rows, with a redistributable copy at `ZefanCai/Open-Jev` (79,116 train rows). The card reports "hard" and "soft-target" rows, so some targets are soft. Their origin is not stated on the card — [Open-Jev-9B](https://huggingface.co/ZefanCai/Open-Jev-9B)
- Jeff-1.0: cross-entropy SFT. The training data "includes sources with non-commercial terms". No JevBench items were used. Full composition is in the paper, which I did not read — [Jeff](https://huggingface.co/jgeuter/Jeff-1.0-Qwen-4B)
- Jev-Omni: "nothing in it was trained on Jev output". It used a 30,000-question fine-tuning run whose source is not given — [Jev-Omni](https://huggingface.co/akhilaaa3/Jev-Omni)

**Undocumented**
- The base Laya and laya-multilingual cards do not name their training datasets or say whether labels are human or teacher-generated. They mention a "teacher" only in connection with the typed-decisions benchmark — [Laya README](https://huggingface.co/convaiinnovations/laya/raw/main/README.md)
- sys1-nano gives counts only. The mentat-sys1-v0.3 card has no training-data section — [sys1-nano](https://huggingface.co/sulabhkatiyar/sys1-nano); [mentat](https://huggingface.co/yunqu/mentat-sys1-v0.3)

### Inferences
- For a distillation contrast in TypedMoral, the cleanest pairs are:
  - **Jev-distilled vs Jev:** JEV-9B against the Jev API. This cannot run on 4 GB locally, but it isolates pure distillation.
  - **Teacher-distilled vs human-label models at the same size:**
    - laya-typed-decisions (teacher) against open-jev-deberta-v3-large (human gold labels): both about 0.42–0.43B encoders, both fit in fp16 on 4 GB.
    - Jev-Style v3 (partly teacher) against OpenThai-SystemOne (mostly public labels): both 0.8B Qwen3.5.
- Scores against typed-decisions or Jev-labelled data measure agreement with a teacher, not correctness. Any moral-judgement audit should keep human-labelled evaluation separate.

### Gaps
- What the Laya base checkpoints were trained on. The GitHub repo or Dev.to write-up may say, but I did not check.
- How the `Luni/laya-jev-benchmark` and `ZefanCai/Open-Jev` targets were generated.

## Which are mature enough to include, and which are toys?

### Takeaway
The models that are mature **and** run on 4 GB are laya, laya-multilingual and laya-typed-decisions (pip package, Jev-compatible server, many downloads, independent reproduction), open-jev-deberta-v3-large (4.0K downloads, gold labels, demo Spaces, live inference) and Jev-Style-0.8B-v3 (pip package, GGUF parity checks, preregistered claims). OpenThai-SystemOne is a mature 0.8B option, but it is Thai-focused. Kev-4B and Jeff-1.0 are mature but need about 16 GB. sys1-fast-encoder-v2 (16 downloads), sys1-nano (10), mentat (0 downloads shown) and most single-author RLCD-named repos are toys or early-stage, though sys1-nano and mentat do document their interfaces.

### Cited Findings
- Laya: 55.0K downloads, 5,803 likes, a pip package, a `laya-serve` Jev-compatible endpoint, and an independent reproduction that matched headline accuracy — [HF](https://huggingface.co/convaiinnovations/laya); [alphaXiv 2609.33843](https://www.alphaxiv.org/abs/2609.33843)
- open-jev-deberta: 4.0K downloads, 74 likes, 7 Spaces, HF inference provider "live" — [HF](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large)
- Kev-4B: 27.9K downloads, 157 likes, more than 17 Spaces, a detailed card with locked test protocols, paired bootstrap CIs and staged training — [kev-4b](https://huggingface.co/jaredpalmer/kev-4b)
- Jev-Style v3: a pip package, GGUF parity of 240/240 rows against FP32, a browser Space, and Wilson CIs on JevBench — [Jev-Style v3 GGUF](https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3-GGUF)
- Jeff-1.0 has an accompanying arXiv paper (2610.17205) and the OpenDecisions dataset (2,352 rows) — [HF paper](https://huggingface.co/papers/2610.17205)
- dknguyen2304/openjev-rlcd-qwen3-4b-v1: "Status: training in progress (v1, single-category checkpoint)", SNIPS only — [HF](https://huggingface.co/dknguyen2304/openjev-rlcd-qwen3-4b-v1)
- notnotsamuel/LFM2.5-350M-RLCD is "Inference only: no training or fine-tuning, and no reproduction of TypeSafe.ai's proprietary Jev training method". Its scores "are not calibrated confidence" and it exposes no probability API — [HF](https://huggingface.co/notnotsamuel/LFM2.5-350M-RLCD)
- On the answer-verification leaderboard, Laya's typed and multilingual checkpoints fall below a content-blind baseline. A model can be mature as software yet weak on a given task axis — [leaderboard](https://huggingface.co/spaces/mayafree/typed-decision-leaderboard)

### Inferences
- **Suggested local (4 GB) audit set:**
  1. laya (English).
  2. laya-typed-decisions (teacher-trained).
  3. open-jev-deberta-v3-large (human gold labels).
  4. Jev-Style-0.8B-v3 (decoder-based, long context, Q4 or bf16).
  5. Optionally kenning-large-v0.6 or OpenJev Verdict as additional encoder baselines.
  6. sys1-nano as a tiny-model floor.
- **Optional with a larger GPU:** Kev-4B (human labels, explicitly no Jev outputs) and Jeff-1.0-Qwen-4B (NC licence). Both are worth running if a 16 GB+ GPU is available.
- **Interface:** several models expose a TypeSafe-compatible `/v1/systemone` (laya-serve, Kev, OpenThai, Open-Jev-9B, Jev-Style, kenning). One HTTP adapter could therefore audit Jev and these open models the same way.
- **Calibration:** check each model's shipped temperatures. Laya-typed's shipped temperatures made it *under*-confident, so the audit should report both raw and refit calibration.

### Gaps
- No independent third-party evaluation of Kev, Jev-Style or OpenThai on human-labelled moral or value data was found.

## Are there open reimplementations of Jev's RLCD training?

### Takeaway
Yes, but only a few are actual RL with proper-scoring-rule rewards:
- Convai's Laya (RLCD as Convai describes it).
- **OpenJev-RLCD** (arXiv 2609.38850, code at `github.com/ZimmyGao/openjev-rlcd`). This is the most rigorous public implementation.
- An in-progress GRPO + Brier-reward Qwen3-4B (`dknguyen2304`).

Many "RLCD"-named HF repos are actually supervised learning plus temperature scaling (heman10x) or inference-only (notnotsamuel). Several strong open models (Kev, Jeff, Open-Jev-9B, the pngwn scorer) deliberately use plain cross-entropy SFT instead.

### Cited Findings
- **OpenJev-RLCD** (Zhimin Gao and Pichao Wang, 2026-09-30): "a working implementation of reinforcement learning for calibrated decisions (RLCD) for reasoning models: the model samples a rationale, and we score the answer distribution it commits to afterwards with a strictly proper scoring rule". The recipe is two-stage, "calibrate, then reinforce". It uses Qwen3-1.7B on two reasoning tasks with 3 seeds and matches or beats SFT, RFT/STaR and GRPO (each temperature-scaled). It also states: "When uncertainty comes from annotator disagreement, RLCD provably cannot beat cross-entropy." Code: https://github.com/ZimmyGao/openjev-rlcd (44 stars) — [HF paper 2609.38850](https://huggingface.co/papers/2609.38850)
- **Laya**: a distribution-reporting policy with Gaussian logit noise for exploration and a reward from a strictly proper scoring rule (log + spherical, plus RPS for ordinal questions), trained with REINFORCE and a group-mean baseline. laya-typed-decisions adds soft cross-entropy against teacher distributions — [Laya card](https://huggingface.co/convaiinnovations/laya)
- **dknguyen2304/openjev-rlcd-qwen3-4b-v1**: GRPO in XiaomiMiMo/verl with reward `1 - (confidence - is_correct)^2` and a 64-token JSON output. It is descended from `workszop/openjev`, which was renamed **SemIf**. It is in progress and covers SNIPS only — [HF](https://huggingface.co/dknguyen2304/openjev-rlcd-qwen3-4b-v1)
- **heman10x "rlcd-modernbert-151m"**: despite the name, it is trained with a "composite Cross-Entropy + Brier Score loss" followed by L-BFGS temperature scaling. That is supervised learning, not RL — [HF](https://huggingface.co/heman10x/rlcd-modernbert-151m)
- **Jeff-1.0**: "No reinforcement learning, reward model or auxiliary loss". The paper argues that open instruction models already have System One ability through letter-logit readout, and that SFT then beats Jev — [Jeff](https://huggingface.co/jgeuter/Jeff-1.0-Qwen-4B); [2610.17205](https://huggingface.co/papers/2610.17205)
- **Kev-4B**: cross-entropy over options, with option shuffling and "none of the above" minimal pairs, plus a single temperature. There is no RL — [kev-4b](https://huggingface.co/jaredpalmer/kev-4b)

### Inferences
- OpenJev-RLCD's result that RLCD cannot beat cross-entropy when uncertainty comes from annotator disagreement bears directly on moral judgements, where disagreement is intrinsic. SFT on soft human-vote distributions may be the right baseline against an RLCD-trained model.

### Gaps
- I did not inspect these RLCD-named repos: `monotykamary/LFM2.5-2.6B-RLCD`, `anthonym21/qwen3-0.6b-rlcd-decision`, `gyung/Qwev-9B-RLCD`, `Foodoo1/Qwen3-14B-RLCD-Decision-LoRA`, `SoMarkAI/mJev-Qwen3-VL-4B-RLCD`, `AstroHan/decision-head-qwen3.5-4b-rlcd-32k`, `ya9919/sharp-421m-rlcd-*`, `Snugasabug/laya-finetuned-rlcd` and `jmrenouard/microllm-rlcd2-decision-head`. The last is linked to the OpenJev-RLCD paper page.
- StartLux-Decision (arXiv 2610.17309, "Reinforcement Learning for Calibrated Deliberative Decisions") — I read the title only.
- TypeSafe's own RLCD reward and data remain undisclosed (see the earlier models.md notes).
