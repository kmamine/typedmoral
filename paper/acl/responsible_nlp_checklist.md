# ARR Responsible NLP Research checklist: draft answers

Source: https://aclrollingreview.org/responsibleNLPresearch/ (fetched 2026-10-29). The checklist is filled in the OpenReview submission form. Section pointers refer to `main.pdf` in this folder: numbered sections 1 to 7, the unnumbered Limitations and Ethics Statement, and appendix sections A onward (appendix letters follow the order in `sections/appendix.tex`: A Reproducibility and Runs, B Benchmark Construction, C Prompts, D Metric Definitions, E Controls, F Label-direction checks, G Parser fix, and so on).

Items marked **OWNER** need a decision or a fact that only the owner can supply. Do not submit until they are resolved.

## A. For every submission

**A1. Did you describe the limitations of your work?** Yes. Limitations section (after Section 7), plus Sections 3 and 4 (exploratory status and deviations) and Appendix "Pre-registration Draft and Deviations".

**A2. Did you discuss any potential risks of your work?** Yes. Ethics Statement: misreading of model-human agreement as moral correctness, use of the benchmark as an optimisation target towards majority opinion, populations behind the human data, sensitive scenario content.

## B. Did you use or create scientific artifacts? Yes (datasets, open models, code, and a derived benchmark)

**B1. Did you cite the creators of artifacts you used?** Yes. Datasets: Section 3 (Moral Machine, MoralExceptQA, MoCa, Scruples). Models: Section 4 and Appendix "Model roster" and pinned-commit table (Laya checkpoints, OpenJev-DeBERTa, JevStyle-0.8B, GLiClass-Edge, Qwen3). **OWNER**: confirm that Laya, OpenJev-DeBERTa, JevStyle-0.8B and GLiClass-Edge have citable papers or model cards. If not, cite the Hub pages as footnotes, which the current text does not do (they appear as checkpoint ids in the appendix table).

**B2. Did you discuss the license or terms for use and/or distribution of any artifacts?** Yes. Appendix B, licence table, records the licence field per source: MoralExceptQA CC BY-NC-SA 4.0 (stated by the source); for Moral Machine, MoCa and both Scruples subsets no licence is stated, and we wrote to the dataset authors in October 2026 about reuse. Items are reformatted from the public releases without rewriting their content, and every source is cited (Section 3). Licences of the model checkpoints are not stated in the paper. **OWNER**: (i) look up and add the licence of each model checkpoint; (ii) decide the licence of the released TypedMoral derivative (it cannot be more permissive than the most restrictive included source; MoralExceptQA is share-alike).

**B3. Did you discuss if your use of existing artifact(s) was consistent with their intended use? For artifacts you create, do you specify intended use and compatibility with the original access conditions?** Yes. Use is research evaluation only. The Ethics Statement states the intended use (audit, not an optimisation target). MoralExceptQA is non-commercial share-alike, so a derivative that includes its text must carry the same terms. The intended-use statement still has to go into the dataset card.

**B4. Did you discuss the steps taken to check whether the data contains information that names or uniquely identifies individuals or offensive content?** Partially. Ethics Statement says the data include Reddit text about real conflicts and dilemmas about harm to people, and that no personal information was searched for or added. No scripted PII or offensive-content scan was run. **OWNER**: either run and report a PII scan on the Scruples text before any release, or keep this answer as "No scan was performed" with that justification.

**B5. Did you provide documentation of the artifacts (domains, languages, linguistic phenomena, demographic groups)?** Partially. Section 3 and Appendix B describe sources, English-only language, construction, tags, and Limitations notes the populations (MTurk, Reddit, web game). Demographics of the source annotators are not reported because the source papers give them only in part. **OWNER**: write the dataset card (not yet in the repository) and add what the source papers state about annotators (for example Moral Machine participants are self-selected web visitors, Scruples votes are Reddit users and crowd annotators).

**B6. Did you report relevant statistics like the number of examples, details of train/test/dev splits?** Yes. Table 1 (Appendix B) and Section 3: 2,010 items, dev 203 and test 1,807, stratified by source and agreement bin, seed 20261024, with per-source counts, votes per item, entropy and truncation.

## C. Did you run computational experiments? Yes

**C1. Did you report the number of parameters, the total computational budget (GPU hours), and computing infrastructure?** Yes. Model roster table (parameters, precision, draws) and run-cost table (wall time per configuration, 54.4 hours in total, peak VRAM) in Appendix A; hardware is one RTX 2050 with 4 GB VRAM, except Mammoth-27B on Baseten's hosted API. DeBERTa and GLiClass-Edge parameter counts are marked "n/r" (not recorded) in the roster table. **OWNER**: fill in those two counts from the model cards.

**C2. Did you discuss the experimental setup, including hyperparameter search and best-found hyperparameter values?** Yes. Section 4 and Appendices A, C and E. The audited models are used as released at pinned commits and are not trained. Two things are fitted. (i) One temperature per model, chosen on the dev split by grid search (600 values from 0.05 to 100) to minimise JSD; values in the temperature table (Appendix E). (ii) The positive control, DeBERTa-v3-small fine-tuned on human distributions of 12,000 Scruples and Moral Machine items not in TypedMoral, with learning rate and epoch selected on dev (Appendix E, positive-control table). Prompts are one template per format and source plus fixed variants; the V1 wording was revised once using dev data (Appendix C).

**C3. Did you report descriptive statistics about your results (error bars, summary statistics), and is it transparent whether you report max, mean, or a single run?** Yes. Section 4 (Statistics) and Section 5: 95% bootstrap intervals over items (10,000 resamples), cluster bootstrap and equal-weight-source estimates (Appendix E), paired tests with Holm correction within families and within sources. System One models use one draw per prompt (deterministic for the local models; for Mammoth-27B a three-draw pilot showed 96% of prompts identical and a largest difference of 0.025); Qwen3-0.6B uses 10 sampled draws per prompt and its answer is the mean distribution. No run-to-run variation over seeds is reported for the sampled model beyond that.

**C4. If you used existing packages, did you report the implementation, model, and parameter settings?** Partially. Appendix A lists torch, transformers and bitsandbytes versions, the 4-bit NF4 setting for Qwen3-4B, and the metric definitions are in Appendix D (JSD base 2, bootstrap, permutation and McNemar tests). Versions of the statistics libraries (for example scipy, statsmodels) are not listed. **OWNER**: add them from the lock file.

## D. Did you use human annotators or research with human participants?

The study used existing human vote data and collected no new human data. The deontology tags for 34 MoCa stories were produced by a single annotator (an author), and the MoralExceptQA tags follow a fixed rule. Answer "No" to the section and justify as below, unless the owner counts the tagging as annotation work.

**D1. Full text of instructions given to participants.** No (not applicable): no participants or crowdworkers were recruited for this paper. The tagging rule for deontology is stated in Appendix B.

**D2. Recruitment and payment.** No (not applicable): no participants were recruited or paid. The original sources used MTurk, Reddit and a public web game; their payment terms are not reported here. A planned second tagger has not been engaged, and the paper states that no agreement statistic exists. **OWNER**: if a second annotator is hired before submission, report recruitment, pay and the kappa value, and change this answer.

**D3. Consent from people whose data you are using.** Partially. We use public datasets released by their authors, and the Scruples text is Reddit-derived. The paper does not claim consent was obtained for the original posts. The Ethics Statement says that item text, including the Reddit-derived anecdotes, was sent to one hosted API (Mammoth-27B on Baseten). **OWNER**: state the consent and terms context of each source (Moral Machine participants played a public game, MoCa and MoralExceptQA used crowdworkers) after reading the source papers.

**D4. Ethics review board approval.** No. No new human-subjects data were collected, so no review was sought. **OWNER**: confirm with your institution that secondary analysis of public datasets is exempt.

**D5. Basic demographic and geographic characteristics of the annotator population.** No. The paper says only that votes come from MTurk, Reddit and a web game (Limitations, Ethics Statement) and that the populations are mostly Western and online. **OWNER**: add source-paper statistics if you want to answer "Yes".

## E. Did you use AI assistants in your research, coding, or writing? Yes

**E1. If you used any AI assistants, did you include information about your use?** Yes. Ethics Statement, last paragraph: AI assistants were used for coding, analysis scripts and drafting and editing of the text, with the authors specifying the study design and checking outputs and numbers. **OWNER**: confirm that this describes your use accurately, name the tools if you want to, and confirm that you have reviewed every number against the cached outputs.
