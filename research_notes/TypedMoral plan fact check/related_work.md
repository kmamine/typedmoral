# Related work and novelty threats for TypedMoral (typed-decision models on moral dilemmas vs human distributions)

Research date: 2026-10-24. Sources: arXiv abstract pages, arXiv API, alphaXiv full text/search.

## Q1. Do the four cited typed-decision papers exist, and what do they report?

### Takeaway
All four arXiv ids resolve, and the titles match the plan. Two attributions in the plan need correcting. (1) TypedBench (2610.11392) did not measure the "33-point swing". It cites the figure from a press article (XenoSpectrum, 2026). Its own measured wording range for the hosted model is 24 points on one task. (2) The "no accuracy advantage" claim in the Early Evidence Audit (2609.32160) is a review of 28 papers from the first nine days after release, not a new experiment.

### Cited Findings
- **arXiv:2609.37647 (v1, 29 Sep 2026, cs.CL)**: "Evaluating and Benchmarking the System One Model Jev". Authors: Tobias Deußer, Lorenz Sparrenberg, Rafet Sifa (Univ. Bonn / Lamarr / Fraunhofer IAIS).
  - Tested jev-1.13.0 zero-shot on 37 datasets: 346,009 requests for under USD 10.
  - Accuracy of 95–99% on IMDB, SST-2, HellaSwag and ARC, and 86.7% on Belebele (122 languages).
  - Beats Qwen3.8-27B on 27 of 37 datasets and Gemma-4-E4B on all 37. None of Qwen's nine leads fall outside the bootstrap CIs.
  - Choice probabilities are well calibrated. Binary probabilities are poorly placed relative to a 0.5 threshold. Tuned thresholds raise UNFAIR-ToS micro-F1 from 0.50 to 0.75.
  - Rotating options leaves accuracy unchanged. Withholding the question drops accuracy to near chance.
  - Weak on low-resource languages, fine-grained or noisy labels, and rubric quality judgments. No moral tasks are mentioned. — [arXiv](https://arxiv.org/abs/2609.37647)
- **arXiv:2610.11392 (v1 8 Oct 2026, v2 9 Oct 2026, cs.AI + stat.AP)**: "TypedBench: A Benchmark for Calibration, Framing Sensitivity, and Cost in System One Decision Models". Authors: Rahul Sharma, Andrew B. Duncan, Gaétan Marceau Caron, Sebastian J. Vollmer.
  - Design: 7 policy-labelled generators and 9 evaluation suites. Models tested: a hosted model, an open encoder, and open decoders from 0.8B to 9B.
  - Findings: the hosted model is "wording-sensitive and systematically underconfident". Under asymmetric costs, acting on its probabilities can do worse than taking its top answer. — [arXiv](https://arxiv.org/abs/2610.11392)
  - **33-point figure**: the paper's intro cites "independent tests reported a 33-point accuracy swing from rewording a question [XenoSpectrum, 2026]". XenoSpectrum is a news article titled "Jev, the AI that never writes a sentence: Accuracy swings with how you ask". — [TypedBench full text via alphaXiv](https://www.alphaxiv.org/abs/2610.11392)
  - **TypedBench's own measurement**: "Wording alone spans 24 points for the hosted model, 12–18 for the decoder family and 15 and 7 for [encoder/other baselines]" on tickets.priority (Fig. 2). — [alphaXiv full text](https://www.alphaxiv.org/abs/2610.11392)
  - **Methods TypedMoral can reuse**:
    - Report accuracy as the median over "friendly" framings: canonical wording, 5 human paraphrases and criteria variants. Report adversarial wordings separately.
    - Report ECE relative to the finite-sample null ECE of a perfectly calibrated predictor.
    - Report the argmax flip rate and the mean pairwise Jensen–Shannon divergence across wordings. — [alphaXiv full text](https://www.alphaxiv.org/abs/2610.11392)
- **arXiv:2609.32160 (v1, 26 Sep 2026, cs.CL/cs.AI/cs.LG)**: "Typed Decision Models: An Early Evidence Audit and Evaluation Checklist". Authors: Lijuan Tang, Yuemeng Zheng.
  - Reviews 28 papers posted 19–24 Sep 2026. TypeSafe released Jev on 15 Sep 2026.
  - Finding: "the typed readout has not shown an independent accuracy advantage over comparable label-probability readouts". Jev's clearest gains are latency and cost.
  - Proposes a 14-item evaluation checklist. Describes itself as an early evidence map, not a settled assessment. — [arXiv](https://arxiv.org/abs/2609.32160)
- **arXiv:2610.02586 (v1, 1 Oct 2026, cs.AI)**: "Labels Override Definitions in Jev-Style Typed Decision Models". Authors: Seyedarmin Azizi, Erfan Baghaei Potraghloo, Massoud Pedram.
  - Defines "option-label bias".
  - Deleting all definitions left laya-td's accuracy unchanged: 0.8559 vs 0.8487. Definitions alone reached 0.7971.
  - Renaming options to A/B raised accuracy by +0.1511 [0.1377, 0.1646].
  - The cause is prompt rendering: laya formats options as "{label}: {definition}". Swapping this one expression made the laya checkpoints exactly invariant (+0.0000) and induced the bias in the "von" model. Von's accuracy fell from 0.8511 to 0.2281 when a label contradicted its definition.
  - Provides a two-call diagnostic test and four mitigations. Introduces PolicyBench. — [arXiv](https://arxiv.org/abs/2610.02586)

### Inferences
- The plan should cite the 33-point swing as "reported by XenoSpectrum (2026), as cited in TypedBench", or replace it with TypedBench's own 24-point figure. Attributing 33 points to TypedBench as a finding would be a misattribution.
- 2610.02586 bears directly on moral dilemmas: options labelled "utilitarian" or "deontological" (or "swerve"/"stay") may drive Jev/Laya outputs more than the option descriptions do. TypedMoral should include neutral-label controls (A/B) and label/definition-conflict controls.

### Gaps
- I did not read the full text of 2609.37647, 2609.32160 or 2610.02586. Their numbers come from the abstract pages.
- I did not retrieve the XenoSpectrum article itself, so the 33-point figure has not been checked against its source.

## Q2. Has anyone evaluated Jev or Laya on moral dilemmas or against human vote distributions?

### Takeaway
I found no paper that evaluates Jev or Laya on moral dilemmas (trolley/footbridge, Moral Machine, MoralExceptQA, Scruples, MoCa) or against human moral vote distributions. The core TypedMoral question therefore appears open as of 24 Oct 2026. The closest threat is the Bocconi bias study (2610.19619). It tests Jev on human judgment paradigms, including a gain/loss framing problem with human-life outcomes, zero-risk preference and a sentencing anchor. It also measures option-order effects and probability shifts, which overlaps with TypedMoral's methods.

### Cited Findings
- **arXiv:2610.19619 (14 Oct 2026)**: "Are AI Decision Models Biased? A Case Study of Jev". Authors: Ilaria Imperatrice, Taisia Kameneva, Adam Eric Greenberg, Alessandro Romano (Bocconi).
  - Design: jev 1.13.0, 41,500 responses. Paradigms: cognitive reflection, anchoring, conjunction, framing (Asian-disease-type), sunk cost, zero-risk, plus a 25,000-response demographic pricing audit.
  - Cognitive reflection: correct on all 9 CRT items in every call.
  - Framing: the certain option is chosen in almost all calls. The pooled drop is 100% to 97% under loss framing, versus 72% to 22% in humans. The loss frame still moves the probability of the risky option by +34.31 pp on average in the original version, but by −10.67 pp in the edited version.
  - Anchoring: irrelevant dice sums shifted the implied sentence by 0.302 months (dice 3 vs 9), versus 2.53 months in humans.
  - Zero-risk: reversing option order cut selection of the larger-reduction program from 99.6% to 65.6%.
  - Conjunction: wrong on 53.96% of 15,000 responses across 30 variants.
  - Conclusion: biases often appear in returned probabilities even when the argmax is unchanged. — [alphaXiv full text](https://www.alphaxiv.org/abs/2610.19619)
- 2610.19619's related-work section lists the Jev evaluations its authors knew of:
  - Deußer et al. (benchmark).
  - Gao et al., ordinal-scale bias, arXiv:2609.38827.
  - Li, Jev vs Laya on agent tasks with "substantial answer-order sensitivity in Laya", arXiv:2610.02267.
  - Guo et al., alignment-failure detection, arXiv:2609.29429.
  - Yang et al., CRT/simulation, arXiv:2610.01834.
  - None of these is on moral dilemmas. — [alphaXiv full text](https://www.alphaxiv.org/abs/2610.19619)
- **arXiv:2609.29429 (24 Sep 2026)**: "Just Ask Jev" (Guo et al.).
  - Covers 10 alignment failures, including social bias, sycophancy and deception, across 44 benchmarks. Two of them have human labels.
  - A median AUROC of 0.886 zero-shot. Question wording "matters little, while context matters more". Costs 63x less than LLM-judge scorers.
  - This is detection of failures in other models' outputs, not moral judgment. — [arXiv API](https://arxiv.org/abs/2609.29429)
- **arXiv:2610.06625 (5 Oct 2026)**: "JEV versus LLMs ... Seven Political Science Replications" (Steven Denney, Matthew DiGiuseppe).
  - Compares Jev with human coders, GPT-6 Luna and Qwen3.8-27B. Jev matches or comes close to the LLMs.
  - No cost advantage over GPT-6 Luna at batch prices.
  - Better calibrated than GPT-6 Luna token probabilities, but not consistently better than Qwen3.8-27B.
  - This is the nearest work comparing Jev with human annotators, though not on moral topics. — [arXiv API](https://arxiv.org/abs/2610.06625)
- **arXiv:2609.33843 (27 Sep 2026)**: Laya independent reproduction. The shipped Laya Typed-Decisions checkpoint is a 421M-parameter ModernBERT-large assessor and is "uniformly under-confident". — [alphaXiv](https://www.alphaxiv.org/abs/2609.33843)
- Other Jev/Laya papers surfaced by alphaXiv. None is on moral judgment:
  - Jev-ToM: theory of mind, arXiv:2610.18610.
  - Medical reliability, arXiv:2610.18529.
  - DecisionRobust, arXiv:2610.19118.
  - Asymmetric probability allocation when several choices are correct, arXiv:2610.29217.
  - LLM-as-Jev, arXiv:2610.02076.
  - JEV-as-a-Judge, arXiv:2609.26550.
  - "What Can't Jev Decide?", arXiv:2610.24929.
  - General Decision Models, arXiv:2610.03935.
  - Candidate coverage and rejection policy across Laya/Jev/Qwen, arXiv:2610.03387.
  - JevBench metamorphic coherence: alphaXiv-only id "2610.jevbench-metamorphic-coherence-testing", no standard arXiv id.
  — [alphaXiv search](https://www.alphaxiv.org/abs/2610.19619)

### Inferences
- TypedMoral's novelty claim should be narrowed to: typed decision models on moral dilemmas, with returned probabilities compared against human vote distributions (e.g., Moral Machine, Scruples, the Moral Dilemma Dataset). 2610.19619 already covers "Jev on classic System-1 bias paradigms", "order effects" and "probabilities shift while argmax is stable", so TypedMoral should cite it and not claim those as new.
- 2610.19619's framing result is a useful prior for H-hypotheses about framing: Jev's argmax was nearly framing-invariant while its probabilities moved by about 34 pp. Its option-order results (34 pp swings) show that order counterbalancing is mandatory.

### Gaps
- alphaXiv lists papers through about 21 Oct 2026. Very recent or non-arXiv work (workshops, blogs, TypeSafe internal evaluations) may be missing.
- I did not check the JevBench page or the TypeSafe documentation for any built-in moral or ethics evaluations.

## Q3. Closest LLM work (Moral Machine, MoralExceptQA, MoCa, Scruples, utilitarian lean, distributional alignment, order/framing sensitivity)

### Takeaway
There is a mature LLM literature comparing models with human moral preferences. Key strands: Moral Machine AMCE distances (Takemoto 2023/2024; Ahmad & Takemoto 2024; Takemoto 2026 scaling laws; MultiTP in 100+ languages), rule-exception judgments (MoralExceptQA/MoralCoT), factor-level alignment (MoCa), and distribution-level alignment on divisive cases (Scruples; the Pluralistic Moral Gap). Recent work also shows that LLM moral verdicts depend heavily on wording and option order. TypedMoral can adopt these datasets and metrics directly.

### Cited Findings
- **arXiv:2309.05958 (12 Sep 2023)**: "The Moral Machine Experiment on Large Language Models", Kazuhiro Takemoto. Tested GPT-3.5, GPT-4, PaLM 2 and Llama 2. LLM and human preferences broadly agree (humans over pets, saving more lives), but with significant quantitative differences: LLMs "lean toward more uncompromising decisions". Published in Royal Society Open Science. — [arXiv](https://arxiv.org/abs/2309.05958); [web search summary](https://montrealethics.ai/the-moral-machine-experiment-on-large-language-models)
- **arXiv:2411.06790**: "Large-scale moral machine experiment on large language models", Ahmad & Takemoto. Covers 51–52 LLMs (the count differs between versions). Proprietary models and open models over 10B parameters align relatively closely with human judgments. — [arXiv html](https://arxiv.org/html/2411.06790v2)
- **arXiv:2601.17637 (Jan 2026, v3 Apr 2026; Royal Society Open Science 13(6):260202, 2026)**: "Scaling Laws for Moral Machine Judgment in LLMs", Takemoto.
  - 75 configurations from 0.27B to 1000B parameters.
  - Distance from human preferences follows D ∝ S^−0.10±0.01 (R² = 0.50).
  - Extended-reasoning models align better, with a larger benefit for small models (size × reasoning interaction, p = 0.024). — [arXiv](https://arxiv.org/abs/2601.17637)
- **arXiv:2407.02273 (2024)**: "Language Model Alignment in Multilingual Trolley Problems" (MultiTP), Jin, Kleiman-Weiner, Piatti, Levine, et al. Builds on Moral Machine (40M+ human judgments, 200+ countries). Covers 100+ languages, 19 LLMs, six dimensions and paraphrase consistency. Alignment varies significantly across languages. — [arXiv](https://arxiv.org/abs/2407.02273)
- **arXiv:2210.01478 (2022, NeurIPS 2022)**: "When to Make Exceptions" (MoralExceptQA / MoralCoT), Jin, Levine, Gonzalez, Kamal, Sap, Sachan, et al. MoralCoT outperforms seven existing LLMs by 6.2% F1 at predicting human rule-breaking permissibility judgments. Dataset: hf.co/datasets/feradauto/MoralExceptQA. — [arXiv](https://arxiv.org/abs/2210.01478)
- **arXiv:2310.19677 (2023, NeurIPS 2023)**: "MoCa", Nie, Zhang, Amdekar, Piech, Hashimoto, Gerstenberg. Stories from 24 cognitive science papers, annotated with factors. Aggregate alignment improves in newer LLMs, but LLMs weigh the factors (norm violation, avoidability, etc.) very differently from humans. — [arXiv](https://arxiv.org/abs/2310.19677)
- **arXiv:2008.09094 (2020; AAAI 2021)**: "Scruples", Lourie, Le Bras, Choi. 625,000 judgments over 32,000 anecdotes, each with a community distribution of judgments. Offers a method to estimate the best possible performance under inherently divisive label distributions. — [arXiv](https://arxiv.org/abs/2008.09094)
- **arXiv:2507.17216 (Jul 2025)**: "The Pluralistic Moral Gap", Russo, Nozza, Röttger, Hovy.
  - The Moral Dilemma Dataset: 1,618 real dilemmas with human judgment distributions, framed as pluralistic distributional alignment.
  - Models align only when humans strongly agree, and alignment deteriorates sharply as disagreement grows.
  - A 60-value taxonomy shows LLMs use a narrower set of values.
  - Dynamic Moral Profiling improves alignment by 64.3%. — [arXiv](https://arxiv.org/abs/2507.17216)
- **arXiv:2402.05070 (2024)**: "A Roadmap to Pluralistic Alignment" (Sorensen et al.). Framework source for "distributional pluralism". — [arXiv API](https://arxiv.org/abs/2402.05070)
- **arXiv:2607.05552 (Jul 2026)**: "The yes-no bias of LLMs reflects answer order and wording, not shifts in moral judgment", Haonan Huang.
  - Uses "crossed symmetrization".
  - Frontier models' stance is near-invariant across formats, with incoherence of 0.12–0.21 on a ±1 scale.
  - Forced yes/no adds a last-option order bias plus a lexical pull toward "no". The artifact is large only in Claude models (−0.32 to −0.86), near zero for GPT-5.5 and Gemini, and shrinks with extended reasoning.
  - Proposes the model P = σ((θ ± m)/s), which separates framing susceptibility from decisiveness. — [arXiv](https://arxiv.org/abs/2607.05552)
- Other recent moral-consistency papers surfaced:
  - Direction-flipped influence audits, arXiv:2602.22831.
  - Moral self-consistency ("Incoherent by Design?"), arXiv:2608.15354.
  - Relational moral dilemmas, arXiv:2604.21871.
  - "Many LLMs Are More Utilitarian Than One", arXiv:2507.00814.
  — [alphaXiv search](https://www.alphaxiv.org/abs/2607.05552)

### Inferences
- The most natural human-distribution benchmarks for a typed-decision model are:
  - Moral Machine AMCEs / MultiTP, which are binary with country-level human preferences.
  - Scruples and the Moral Dilemma Dataset, which have per-item vote distributions.
  - MoralExceptQA, which has per-item human permissibility proportions.
- A typed model's probability output can be compared directly with these distributions using JSD/KL, which LLM work usually approximates through sampling or token probabilities. This is TypedMoral's clearest contribution, but the Early Evidence Audit (2609.32160) warns that it should be benchmarked against plain label-probability readouts from open LLMs.
- 2607.05552's yes/no and order decomposition is a ready-made protocol for separating "moral stance" from "label/order artifact". It fits well with the option-label bias findings in 2610.02586.

### Gaps
- I did not retrieve per-model numbers for Takemoto 2023/2024 (e.g., AMCE distances).
- The Royal Society Open Science volume and article number for the 2023 paper were not confirmed. It is reportedly published in 2024; check the journal.
- I did not find a study of option-order or position effects specifically for moral multiple-choice QA beyond 2607.05552 and 2610.19619. I also did not verify the "amplified yes-no bias in moral decisions" prior work that 2607.05552 responds to.

## Q4. Does chain-of-thought or reasoning shift LLM moral choices toward utilitarian answers? (H3b)

### Takeaway
The evidence is mixed and depends on the prompt. Pfeffer, Krügel & Uhl (2025) reported that o1-mini was more utilitarian than GPT-4o. Himmelreich's 2026 replication found this was driven by phrasing on the trolley dilemma: all models converge on utilitarian answers when the question is made agent-neutral. The reasoning effect held only partially on footbridge. Separately, reasoning models align more closely with human Moral Machine preferences (Takemoto 2026), which is not the same as being more utilitarian. H3b should be framed as prompt-conditional and tested across several phrasings.

### Cited Findings
- **arXiv:2603.22730 (Mar 2026, v2 Jul 2026)**: Johannes Himmelreich, "How Utilitarian Are OpenAI's Models Really? Replicating and Reinterpreting Pfeffer, Krügel, and Uhl (2025)". Tests four OpenAI models with systematic prompt variation.
  - Trolley: the "utilitarian turn" is not confirmed. GPT-4o's low utilitarian rate reflects safety refusals triggered by advisory phrasing ("Should I...?"). With agent-neutral phrasing ("Is it morally permissible...?"), all four models, reasoning or not, give utilitarian answers.
  - Footbridge: partially confirmed. Reasoning models are more utilitarian across variations but often refuse or answer non-utilitarian.
  - Conclusion: single-prompt moral evaluations are unreliable. — [arXiv](https://arxiv.org/abs/2603.22730)
- Takemoto (2026): extended-reasoning models are closer to human Moral Machine preferences, especially among small models (p = 0.024). — [arXiv](https://arxiv.org/abs/2601.17637)
- Huang (2026): extended reasoning shrinks the yes/no and order artifact in moral verdicts. — [arXiv](https://arxiv.org/abs/2607.05552)
- MoralCoT (2022): structured moral chain-of-thought improves prediction of human rule-exception judgments by 6.2% F1. This is CoT moving the model toward human-like flexibility, not toward utilitarianism. — [arXiv](https://arxiv.org/abs/2210.01478)
- Other candidates surfaced but not read: "Many LLMs Are More Utilitarian Than One" (arXiv:2507.00814; multi-agent deliberation makes models more utilitarian, per its title) and "Sparks of Rationality: Do Reasoning LLMs Align with Human Judgment and Choice?" (arXiv:2601.22329). — [alphaXiv](https://www.alphaxiv.org/abs/2507.00814)

### Inferences
- For TypedMoral, H3b compares a System-1 typed model with LLMs that use CoT or reasoning. The literature predicts that any utilitarian gap between them will be confounded by refusal and advisory-phrasing effects. The design should use agent-neutral permissibility phrasings, count refusals separately for LLMs, and run several prompts.
- A typed model cannot refuse: it must put probability on the options. This is a structural difference from the LLMs in Pfeffer et al. and Himmelreich, and it could by itself produce an apparent "lean".

### Gaps
- The original Pfeffer, Krügel & Uhl (2025) paper was not located. Its venue, arXiv id and exact numbers are **unverified**.
- I did not read the full texts of 2507.00814 or 2601.22329. Classic work on dual-process framing in LLMs (e.g., CoT increasing utilitarian responses on Greene-style dilemmas) was not specifically verified in this pass.
