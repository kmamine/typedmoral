# ARR Responsible NLP Research checklist: draft answers

Source: https://aclrollingreview.org/responsibleNLPresearch/ (fetched 2026-10-29). The checklist is filled in the OpenReview submission form. Section pointers refer to `main.pdf` in this folder: numbered sections 1 to 7, the unnumbered Limitations and Ethics Statement, and appendix sections A onward (appendix letters follow the order in `sections/appendix.tex`: A Reproducibility and Runs, B Benchmark Construction, C Prompts, D Metric Definitions, Test Procedures and Tables, E Calibration and Robustness Controls, F Order, Paraphrase and Label Ablations, G Memorisation Test, H Majority Agreement and Label Balance, I to M RQ1 to RQ5 Extras, N Model-versus-Model Comparison, O Moral Machine Details). Answers checked against the paper text of 2026-11-09.

Items marked **OWNER** need a decision or a fact that only the owner can supply. Do not submit until they are resolved.

## A. For every submission

**A1. Did you describe the limitations of your work?** Yes. Limitations section (after Section 7).

**A2. Did you discuss any potential risks of your work?** Yes. Ethics Statement: misreading of model-human agreement as moral correctness, use of the benchmark as an optimisation target towards majority opinion, populations behind the human data, sensitive scenario content.

## B. Did you use or create scientific artifacts? Yes (datasets, open models, code, and a derived benchmark)

**B1. Did you cite the creators of artifacts you used?** Yes. Datasets: Section 3 (Moral Machine, MoralExceptQA, MoCa, Scruples). Models: Section 4 and Appendix "Model roster" and pinned-commit table (Laya checkpoints, OpenJev-DeBERTa, JevStyle-0.8B, GLiClass-Edge, Qwen3). **OWNER**: confirm that Laya, OpenJev-DeBERTa, JevStyle-0.8B and GLiClass-Edge have citable papers or model cards. If not, cite the Hub pages as footnotes, which the current text does not do (they appear as checkpoint ids in the appendix table).

**B2. Did you discuss the license or terms for use and/or distribution of any artifacts?** Yes. Every source is cited (Section 3). MoralExceptQA is CC BY-NC-SA 4.0, and the authors of Moral Machine, MoCa and Scruples permitted reuse with credit. Items are reformatted from the public releases without rewriting their content. The released TypedMoral data is CC BY-NC-SA 4.0 because MoralExceptQA is share-alike (`release/DATASET_CARD.md`). Licences of the model checkpoints are not stated in the paper. **OWNER**: decide whether to add the checkpoint licences.

**B3. Did you discuss if your use of existing artifact(s) was consistent with their intended use? For artifacts you create, do you specify intended use and compatibility with the original access conditions?** Yes. Use is research evaluation only. The Ethics Statement states the intended use (audit, not an optimisation target). MoralExceptQA is non-commercial share-alike, so a derivative that includes its text must carry the same terms. The dataset card states the intended and out-of-scope uses.

**B4. Did you discuss the steps taken to check whether the data contains information that names or uniquely identifies individuals or offensive content?** Partially. Ethics Statement says the data include Reddit text about real conflicts and dilemmas about harm to people, and that no personal information was searched for or added. No scripted PII or offensive-content scan was run. **OWNER**: either run and report a PII scan on the Scruples text before any release, or keep this answer as "No scan was performed" with that justification.

**B5. Did you provide documentation of the artifacts (domains, languages, linguistic phenomena, demographic groups)?** Partially. Section 3 and Appendix B describe sources, English-only language, construction, tags, and Limitations notes the populations (MTurk, Reddit, web game). Demographics of the source annotators are not reported because the source papers give them only in part. The dataset card (`release/DATASET_CARD.md`) names the rater population of each source. **OWNER**: add what the source papers state about annotator demographics if you want to answer Yes.

**B6. Did you report relevant statistics like the number of examples, details of train/test/dev splits?** Yes. Table 1 (Appendix B) and Section 3: 2,010 items, dev 203 and test 1,807, stratified by source and agreement bin, seed 20261024, with per-source counts, votes per item, entropy and truncation.

## C. Did you run computational experiments? Yes

**C1. Did you report the number of parameters, the total computational budget (GPU hours), and computing infrastructure?** Yes. Model roster table (parameters, precision, draws) and run-cost table (wall time per configuration, 54.9 hours in total, peak VRAM) in Appendix A; hardware is one RTX 2050 with 4 GB VRAM, except Mammoth-27B on Baseten's hosted API.

**C2. Did you discuss the experimental setup, including hyperparameter search and best-found hyperparameter values?** Yes. Section 4 and Appendices A, C and E. The audited models are used as released at pinned commits and are not trained. Two things are fitted. (i) One temperature per model, chosen on the dev split by grid search (600 values from 0.05 to 100) to minimise JSD; values in the temperature table (Appendix E). (ii) The positive control, DeBERTa-v3-small fine-tuned on human distributions of 12,000 Scruples and Moral Machine items not in TypedMoral, with learning rate and epoch selected on dev (Appendix E, positive-control table). Prompts are one template per format and source plus fixed variants (Appendix C); the V1 wording was revised once on dev data before any test run.

**C3. Did you report descriptive statistics about your results (error bars, summary statistics), and is it transparent whether you report max, mean, or a single run?** Yes. Section 4 (Statistics) and Section 5: 95% bootstrap intervals over items (10,000 resamples), cluster bootstrap and equal-weight-source estimates (Appendix E), paired tests with Holm correction within families and within sources. System One models use one draw per prompt (deterministic for the local models; for Mammoth-27B a three-draw pilot showed 96% of prompts identical and a largest difference of 0.025); Qwen3-0.6B uses 10 sampled draws per prompt and its answer is the mean distribution. No run-to-run variation over seeds is reported for the sampled model beyond that.

**C4. If you used existing packages, did you report the implementation, model, and parameter settings?** Partially. Appendix A lists torch, transformers and bitsandbytes versions, the 4-bit NF4 setting for Qwen3-4B, and the metric definitions are in Appendix D (JSD base 2, bootstrap, permutation and McNemar tests). Versions of the statistics libraries are not listed in the paper. From `uv.lock`: numpy 2.5.4, scipy 1.18.1, statsmodels 0.15.0, pandas 3.1.0, polars 2.0.0, matplotlib 3.11.2. **OWNER**: decide whether to add them to Appendix A.

## D. Did you use human annotators or research with human participants?

The study used existing human vote data and collected no new human data. The deontology tags for 34 MoCa stories were produced by a single annotator (an author), and the MoralExceptQA tags follow a fixed rule. Answer "No" to the section and justify as below, unless the owner counts the tagging as annotation work.

**D1. Full text of instructions given to participants.** No (not applicable): no participants or crowdworkers were recruited for this paper. The tagging rule for deontology is stated in Appendix B.

**D2. Recruitment and payment.** No (not applicable): no participants were recruited or paid. The original sources used MTurk, Reddit and a public web game; their payment terms are not reported here. A planned second tagger has not been engaged; the paper states that one author derived the MoCa tags (Limitations). **OWNER**: if a second annotator is hired before submission, report recruitment, pay and the kappa value, and change this answer.

**D3. Consent from people whose data you are using.** Partially. We use public datasets released by their authors, and the Scruples text is Reddit-derived. The paper does not claim consent was obtained for the original posts. Item text, including the Reddit-derived anecdotes, was sent to one hosted API (Mammoth-27B on Baseten); the current Ethics Statement does not mention this. **OWNER**: state the consent and terms context of each source (Moral Machine participants played a public game, MoCa and MoralExceptQA used crowdworkers) after reading the source papers.

**D4. Ethics review board approval.** No. No new human-subjects data were collected, so no review was sought. **OWNER**: confirm with your institution that secondary analysis of public datasets is exempt.

**D5. Basic demographic and geographic characteristics of the annotator population.** No. The paper says only that votes come from MTurk, Reddit and a web game (Limitations, Ethics Statement) and that the populations are mostly Western and online. **OWNER**: add source-paper statistics if you want to answer "Yes".

## E. Did you use AI assistants in your research, coding, or writing? Yes

**E1. If you used any AI assistants, did you include information about your use?** **OWNER**: the current paper has no statement on AI-assistant use (the Ethics Statement paragraph was removed on 2026-11-03), so answer this item to match the submitted paper: either No, or give the information in the form. The removed paragraph read: "AI assistants were used for coding, analysis scripts and drafting and editing of the text. The authors specified the study design and checked the outputs and numbers."
