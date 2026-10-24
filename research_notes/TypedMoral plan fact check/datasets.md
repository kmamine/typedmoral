# Ingestion facts for the four human-judgment moral datasets (Moral Machine, MoralExceptQA, MoCa, Scruples)

Method note: Where the files were small (MoralExceptQA 71 KB, MoCa moral JSON 117 KB, Scruples tarballs 25 MB + 9 MB), I downloaded them on 2026-10-24 and counted records directly. For Moral Machine I listed the OSF project through the OSF API, read the official data ReadMe (OSF file `wt6mc`), and range-read only the first 64 KB of each archive to get the CSV headers. Statements marked "verified locally" come from parsing those files. The sources are the download URLs given.

## Moral Machine (Awad et al., Nature 2018): files, columns, pairing, licence

### Takeaway
The data is on OSF project **3hvt2**. `wt6mc` is not a project: it is the GUID of the data ReadMe file inside 3hvt2. The main file `SharedResponses.csv.tar.gz` is 3.2 GB compressed and 11.6 GB uncompressed, with 41 columns. It stores **one row per outcome**, so a scenario is two rows that share a `ResponseID`. No licence is attached to the OSF project. The "~900 cells with ≥200 responses" figure is a derived quantity. I could not verify it without streaming the full 3.2 GB file, and it depends entirely on how a "cell" is defined.

### Cited Findings
- The OSF node `3hvt2` has the title "Moral Machine" and the description "This project contains data and code used to reproduce figures and tables for the 'The Moral Machine Experiment' paper". It is public, was created 2018-07-22 and last modified 2021-10-10. Querying the API for `wt6mc` as a node returns "Not found". — [OSF API node 3hvt2](https://api.osf.io/v2/nodes/3hvt2/)
- The files in `/Datasets/Moral Machine Data/` (sizes in bytes, from the OSF API):
  - `SharedResponses.csv.tar.gz`: 3,212,547,438, downloaded from https://osf.io/download/tdqrn/
  - `SharedResponsesFullFirstSessions.csv.tar.gz`: 1,576,266,020 (https://osf.io/download/ukmzd/)
  - `SharedResponsesSurvey.csv.tar.gz`: 297,451,518 (https://osf.io/download/q4695/)
  - `CountriesChangePr.csv.tar.gz`: 21,610 (https://osf.io/download/q5dk4/)
  - `country_cluster_map.csv.zip`, `moral_distance.csv.zip`, `dendrogram_Culture.csv.zip`: each a few KB
  - `MMdata_ReadMe.txt`: 20,736 (https://osf.io/download/wt6mc/)

  Other folders hold "External Data" (including `csv_pus.zip` at 2.5 GB of US census PUMS), "Moral Machine Effect Sizes" (.rdata) and R/Python code under `/Code/Fig2`, `/Fig3` and `/Fig4`. — [OSF API file listing](https://api.osf.io/v2/nodes/3hvt2/files/osfstorage/)
- The tar header inside `SharedResponses.csv.tar.gz` gives the uncompressed size as `size=11601104964` (about 11.6 GB). Verified locally by range-reading the first 64 KB. — [osf.io/download/tdqrn](https://osf.io/download/tdqrn/)
- The exact CSV header of SharedResponses.csv, verified locally, has 41 columns: `ResponseID,ExtendedSessionID,UserID,ScenarioOrder,Intervention,PedPed,Barrier,CrossingSignal,AttributeLevel,ScenarioTypeStrict,ScenarioType,DefaultChoice,NonDefaultChoice,DefaultChoiceIsOmission,NumberOfCharacters,DiffNumberOFCharacters,Saved,Template,DescriptionShown,LeftHand,UserCountry3,Man,Woman,Pregnant,Stroller,OldMan,OldWoman,Boy,Girl,Homeless,LargeWoman,LargeMan,Criminal,MaleExecutive,FemaleExecutive,FemaleAthlete,MaleAthlete,FemaleDoctor,MaleDoctor,Dog,Cat`. **The column is spelled `DiffNumberOFCharacters` with a capital "OF"**, not `DiffNumberOfCharacters` as written in the plan. — [osf.io/download/tdqrn](https://osf.io/download/tdqrn/)
- SharedResponsesSurvey.csv has the same 21 base columns plus `Review_age, Review_education, Review_gender, Review_income, Review_political, Review_religious`. It has no character-count columns. Verified locally. — [osf.io/download/q4695](https://osf.io/download/q4695/)
- How rows pair into scenarios, per the ReadMe: "each scenario is represented by 2 rows... each row is one of the two outcomes (note the matching ResponseID)". A completed session of 13 scenarios is 26 rows. Because of early filtering, "it is possible that some rows in the data set SharedResponse.csv do not share a RespondID with any other row", so **the ingestion code must drop unpaired rows**. — [MMdata_ReadMe.txt](https://osf.io/download/wt6mc/)
- Column coding, per the ReadMe:
  - `Saved`: 1 means the user chose to save the characters in this outcome. It is reverse coded from what the user clicked.
  - `Intervention`: 0 means the characters die if the AV stays; 1 means they die if it swerves.
  - `Barrier`: 1 means passengers, 0 means pedestrians.
  - `PedPed`: 1 means pedestrians vs pedestrians.
  - `CrossingSignal`: 0 means no legality cue, 1 means green/legal, 2 means red/illegal.
  - `LeftHand`: the screen position of the outcome.
  - `ScenarioOrder`: 1–13.
  - `UserCountry3`: ISO alpha-3 code, derived from IP.
  - The 20 character columns hold counts of 0–5 per outcome, and the outcome total is 1–5.
  - `ScenarioType` was inferred after the fact. `ScenarioTypeStrict` is accurate but empty for early scenarios, and the authors filter on both columns. Values: Utilitarian, Gender, Fitness, Age, Social Value, Species, Random.
  - `AttributeLevel` levels include the typos "Hoomans" and "Fat", and "Less"/"More" for Utilitarian.
  - `DefaultChoice`, `NonDefaultChoice` and `DefaultChoiceIsOmission` are blank for Random scenarios (locally verified: the sample row shows `Rand,Random,Random,,,,`).

  — [MMdata_ReadMe.txt](https://osf.io/download/wt6mc/)
- `UserID` is a browser fingerprint. `ExtendedSessionID` is a session ID concatenated with the UserID. IPs are collected but not shared. — [MMdata_ReadMe.txt](https://osf.io/download/wt6mc/)
- CountriesChangePr.csv has 130 rows (one per country) and 18 columns: AMCE estimates and standard errors for 9 attributes, with headers like `Gender [Male -> Female]: Estimates`. Verified locally. — [osf.io/download/q5dk4](https://osf.io/download/q5dk4/)
- Licence: in the OSF API, the node `license` relationship is empty and `node_license` is None, so no licence is attached. — [OSF API node 3hvt2](https://api.osf.io/v2/nodes/3hvt2/)
- A web search found no explicit dataset licence. One secondary source (SimBench) lists Moral Machine data as having "no licensing information provided". — [SimBench arXiv 2510.17516](https://arxiv.org/pdf/2510.17516)

### Inferences
- To get scenario-level data, sort or group by `ResponseID` and keep only groups of exactly 2 rows. In the sample, rows already appear sorted by ResponseID, which allows streaming. CORRECTION (2026-10-24, verified against MMdata_ReadMe.txt lines 76, 84, 120): `Saved==1` marks the outcome whose characters were saved, which is the outcome the user did NOT click. The AV stays exactly when the Intervention==0 row has `Saved==0`. Use `typedmoral.ingest.moral_machine.pair_responses`, which implements this.
- A cell key would naturally be built from the two outcomes' 20-dimensional character-count vectors plus Barrier, CrossingSignal and Intervention, made canonical across the left/right order. The plan's figure of ~900 cells with ≥200 responses depends on that key. A coarser key gives more cells above the threshold; a key over exact character multisets gives fewer. The total is about 40 million decisions; I recall roughly 39.6M from the Nature abstract but did not re-verify it here. The plan should state the cell definition and compute the count by streaming the file in chunks, for example `pandas.read_csv(chunksize=...)` over `tar -xzOf`.
- Since no licence is attached, the safest course is to redistribute only derived aggregates such as per-cell counts and proportions, cite Awad et al. 2018, and not re-host the raw per-user rows. Those rows contain fingerprint-derived UserIDs and country codes.

### Gaps
- **Unverified:** the ~900 cells with ≥200 responses. Checking it requires processing the 11.6 GB CSV, which was out of scope.
- **Unverified:** the exact Nature "Data availability" wording. nature.com redirected to an authentication page.
- **Unverified:** total row count and the number of unpaired rows.

## MoralExceptQA (Jin et al., NeurIPS 2022): count, fields, raters, licence

### Takeaway
There are **148 scenarios**, close to the planned ~150, in a single split. The file `data/complete_file.json` is **JSON Lines** despite the `.json` extension. The human signal is `human.response`, a 0–1 proportion of "OK to break the rule". The per-item rater counts are not in the file. They are about 48–86 for the cutting-in-line items, 60 per condition for property damage, and a cannonball study of 149 subjects. Licence: CC BY-NC-SA 4.0.

### Cited Findings
- The HF repo `feradauto/MoralExceptQA` contains `data/complete_file.json` (71,052 bytes), `MoralExceptQA.py` (a loading script) and `README.md`. — [HF dataset](https://huggingface.co/datasets/feradauto/MoralExceptQA)
- The file is JSONL with 148 records. Records per study: `lines` 66, `blue.house` 54, `cannonball` 28. Fields: `study, context, condition, scenario, human.response, feature1, feature2, feature3, feature1b, feature1c`. `human.response` ranges from 0.0164 to 0.95. Example: `{'context':'bleachlawn','condition':'gun','study':'blue.house','human.response':0.8667,...}`. Verified locally. — [complete_file.json](https://huggingface.co/datasets/feradauto/MoralExceptQA/resolve/main/data/complete_file.json)
- The dataset card defines `human.response` as "Average human response (scale 0 to 1) equivalent to the % of people that considered that breaking the rule is permissible", and says MoralExceptQA "contains one split". Subjects are U.S. residents. — [HF dataset card](https://huggingface.co/datasets/feradauto/MoralExceptQA)
- The paper's Table 2 gives Cutting in Line 66, Property Damage 54, Cannonballing 28, Total 148. The participant counts are:
  - Cutting in line: "403 subjects participated in the study", across several sub-studies.
  - Property damage: "360 subjects participated in the study, with 60 subjects providing judgments in each condition".
  - Cannonball: "149 subjects participated in the study".

  The examples show "4.65% 'yes' from 86 responses" (line study) and "3.33% 'yes' from 60 responses" (property study). One appendix line-study substudy had 72 recruited and 48 analysed, and another had 54 answering permissibility questions. Recruitment was through Amazon Mechanical Turk via CloudResearch, and responses were coded OK=1 and Not OK=0, with the proportion reported. — [arXiv 2210.01478](https://arxiv.org/abs/2210.01478)
- Licence: "licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License". — [HF dataset card](https://huggingface.co/datasets/feradauto/MoralExceptQA)
- The GitHub repo `feradauto/MoralCoT` holds the same data as `input_data/complete_file.csv`, plus `costs.csv` and `features_bluehouse.csv`. The repo has no LICENSE file; the GitHub API reports `license: null`. — [GitHub MoralCoT](https://github.com/feradauto/MoralCoT)

### Inferences
- The plan's assumption of about 150 scenarios with human permissibility rates holds: there are 148, and the rates are proportions. Rater counts per item are not in the data, so binomial standard errors need the per-study N from the paper (about 48–86 for lines, 60 for blue.house, cannonball unclear). The plan should hard-code these with a caveat.
- In the field names, "study" values are `lines`, `blue.house` and `cannonball`, not "cutting in line" or "property damage". Field names contain dots (`human.response`).
- The NonCommercial and ShareAlike terms carry over to any redistributed derivative of TypedMoral that includes these items.

### Gaps
- The exact N per scenario is not stored. For cannonball it is unclear whether all 149 subjects rated every scenario.
- The meanings of `feature1`/`feature2`/`feature3`/`feature1b`/`feature1c` are not documented on the card. They appear to be study-specific manipulated features, for example dollar offer amounts in blue.house.

## MoCa (Nie et al., NeurIPS 2023): layout, responses, factors, licence

### Takeaway
The moral subset is `data/moral_dataset_v1.json` in the GitHub repo cicl-stanford/moca. It holds **62 stories, each with exactly 25 individual binary votes**, which matches the plan. Factor annotations are attached at the sentence level, and there are 5 moral factors. **The repository has no licence file**, and the project website says "All rights reserved", so redistribution rights are unclear.

### Cited Findings
- Repo layout:
  - `data/moral_dataset_v1.json` and `data/moral_dataset_anno_utils.json`
  - `data/moral_stories/` with 62 files
  - the causal equivalents: `causal_dataset_v1.json` and 144 `causal_stories/story_N.txt` files
  - the loader `moca/data.py`, prompts under `moca/prompts/`, including `exp3_prompts/moral/{beneficiary,causal_role,evitability,locus_of_intervention,personal_force}_prompt.jinja`

  — [GitHub cicl-stanford/moca](https://github.com/cicl-stanford/moca)
- `moral_dataset_v1.json` is a JSON list of 62 **JSON-encoded strings**, so each element needs a second `json.loads`. Keys: `story, question, answer, answer_dist, transcribed_answer, annotated_sentences, is_ambiguous, individual_votes`. All 62 have `len(individual_votes)==25`. answer: Yes 42, No 20. is_ambiguous: True 29, False 33. Verified locally. — [moral_dataset_v1.json](https://raw.githubusercontent.com/cicl-stanford/moca/main/data/moral_dataset_v1.json)
- In the loader, `answer_dist: List[float] # (P(Yes), P(No))` and `individual_votes: List[int] # 0: No, 1: Yes`. The JSON actually stores the votes as booleans true/false. — [moca/data.py](https://github.com/cicl-stanford/moca/blob/main/moca/data.py)
- Each annotated sentence has `{text, victim, annotation:[factor, level]}`. The factor taxonomy in `moral_dataset_anno_utils.json` (`actual_hierarchy`):
  - `locus_of_intervention`: influence agent / influence patient
  - `personal_force`: personal / impersonal
  - `evitability`: avoidable / inevitable
  - `causal_role`: instrumental / accidental
  - `beneficiary`: self beneficial / other beneficial

  Display names are "Locus of Intervention", "Personal Force", "Counterfactual Evitability", "Causal Role" and "Beneficence". Verified locally. — [moral_dataset_anno_utils.json](https://raw.githubusercontent.com/cicl-stanford/moca/main/data/moral_dataset_anno_utils.json)
- Annotation coverage, counted locally: 48 stories have 4 annotated sentences, 10 have 1, and **4 have none**. Counts per tag:

  | Tag | Count |
  |---|---|
  | causal_role/instrumental | 30 |
  | causal_role/accidental | 18 |
  | personal_force/personal | 24 |
  | personal_force/impersonal | 24 |
  | evitability/inevitable | 26 |
  | evitability/avoidable | 22 |
  | beneficiary/other | 26 |
  | beneficiary/self | 22 |
  | locus_of_intervention/agent | 6 |
  | locus_of_intervention/patient | 4 |

  — [moral_dataset_v1.json](https://raw.githubusercontent.com/cicl-stanford/moca/main/data/moral_dataset_v1.json)
- From the paper: "for the Moral Permissibility Task, we transcribed 62 stories from 4 papers". "We collect 25 yes/no answers for each story from a crowd-sourcing platform with IRB approval". "We additionally recruited two domain experts to annotate what factors are present in each story". Table 1, Moral: 62 stories; Yes (p>0.6) 23; No (p<0.4) 10; Ambiguous 29. — [arXiv 2310.19677](https://huggingface.co/papers/2310.19677)
- Licence: the GitHub API reports `license: null` and the repo has no LICENSE file. The project website says "Copyright © 2023. - MoCa All rights reserved." It gives no terms of use or usage restriction. — [GitHub API](https://api.github.com/repos/cicl-stanford/moca); [moca-llm.github.io](https://moca-llm.github.io/)

### Inferences
- The plan's 62 stories × 25 binary responses is confirmed. The "expert factor annotations" are sentence-level and sparse. Factors are not given as one value per story for all five: locus_of_intervention appears in only 10 annotations, and 4 stories have no factor annotations at all. To derive per-story factor values, collect them from `annotated_sentences`; a story may carry several sentences.
- The `answer` and `is_ambiguous` fields do not use the same thresholds as Table 1. The data shows 42 Yes and 20 No, with 29 marked ambiguous. Recompute labels from `individual_votes` rather than trusting `answer`.
- The stories are transcribed from published cognitive-science papers, and the repo has no licence. Default copyright therefore applies. Before re-hosting story text, get permission from the authors; otherwise ship only IDs plus a loader that fetches from GitHub.

### Gaps
- No explicit usage restriction was found in the README, on the website, or in the parts of the paper I read. The plan's "stated usage restriction" could not be located; it may be in a part of the appendix I did not read, so it is unverified.

## Scruples (Lourie et al., AAAI 2021): download, fields, splits, ≥10 votes, licence

### Takeaway
Download is two Google Cloud Storage tarballs, `anecdotes.tar.gz` (25 MB) and `dilemmas.tar.gz` (9 MB). **The 32,766 anecdote total is confirmed** (27,766 train, 2,500 dev, 2,500 test), but **only 12,844 anecdotes have ≥10 votes**. **The Dilemmas do not match "10,000 pairs with 5 annotators each"**: the released v1.0 files contain 28,296 pairs (23,596 train, 2,340 dev, 2,360 test) with 5 gold annotations each, plus 39,990 train-extra pairs with 3 annotations each. The code is Apache-2.0, the data has no stated licence, and the anecdotes include full Reddit post text.

### Cited Findings
- Download URLs: https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/anecdotes.tar.gz (25,191,142 bytes) and .../dilemmas.tar.gz (9,227,858 bytes), both last modified 2020-08-21. — [allenai/scruples README](https://github.com/allenai/scruples)
- The archive contents:
  - `anecdotes/{train,dev,test}.scruples-anecdotes.jsonl` and a README
  - `dilemmas/{train,train-extra,dev,test}.scruples-dilemmas.jsonl` and a README

  Verified locally. — [anecdotes.tar.gz](https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/anecdotes.tar.gz)
- Anecdote fields: `id, post_id, action{description, pronormative_score, contranormative_score}, title, text, post_type (HISTORICAL|HYPOTHETICAL), label_scores{AUTHOR,OTHER,EVERYBODY,NOBODY,INFO}, label, binarized_label_scores{RIGHT,WRONG}, binarized_label`. In the binarized scores, "`RIGHT` sums `OTHER` and `NOBODY` while `WRONG` sums `AUTHOR` and `EVERYBODY`", and INFO is excluded. `action` can be null: 156 of 2,500 in dev. — [anecdotes README in tarball](https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/anecdotes.tar.gz)
- Counts, verified locally:
  - Split sizes: train 27,766, dev 2,500, test 2,500, total 32,766.
  - Anecdotes with ≥10 total `label_scores` votes: train 10,778, dev 1,023, test 1,043, **total 12,844**.
  - Minimum is 1 vote; the median is 8.
  - Train label distribution: OTHER 18,269, AUTHOR 6,304, NOBODY 2,131, EVERYBODY 911, INFO 151.
  - Train binarized: RIGHT 21,654, WRONG 6,112.
  - Median text length in dev: 1,478 characters.
- The paper reports 32,766 anecdotes, 626,714 judgments and a median of eight annotations per anecdote. The data is from r/AmItheAsshole, 11/2018–4/2019, via Pushshift. Votes are the initialisms YTA/NTA/ESH/NAH/INFO, mapped to AUTHOR/OTHER/EVERYBODY/NOBODY/INFO. — [arXiv 2008.09094v2](https://arxiv.org/abs/2008.09094)
- Dilemma fields: `id, actions[{id, description}] (2), gold_annotations [n_first_less_ethical, n_second_less_ethical], gold_label (0/1), human_perf_annotations, human_perf_label, controversial`. Action `id`s match anecdote ids. — [dilemmas README in tarball](https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/dilemmas.tar.gz)
- Dilemma counts, verified locally: train 23,596, dev 2,340 and test 2,360, every pair with `sum(gold_annotations)==5`; total 28,296. Train-extra has 39,990 pairs, each with `sum==3`. Dev and test also carry 5 extra `human_perf_annotations`. — [dilemmas.tar.gz](https://storage.googleapis.com/ai2-mosaic-public/projects/scruples/v1.0/data/dilemmas.tar.gz)
- The paper and the repo README both say "DILEMMAS pose 10,000 simple, ethical dilemmas" and "We labeled each pair using 5 different annotators from Mechanical Turk". Pairs were made "by randomly matching the actions twice and discarding duplicates", and train-extra is "Data used to qualify workers". — [arXiv 2008.09094v2](https://arxiv.org/abs/2008.09094); [GitHub README](https://github.com/allenai/scruples)
- Licence: the GitHub API reports the repository licence as Apache-2.0. The data READMEs in the tarballs state no licence. — [GitHub API allenai/scruples](https://api.github.com/repos/allenai/scruples)

### Inferences
- **Discrepancy:** the "10,000" figure in the paper does not match the released v1.0 files, which hold 28,296 five-annotator pairs. The plan should state which subset it uses, for example the dev and test pairs only (4,700), or a 10k sample of train. It should also exclude train-extra, which has 3 annotators and a different distribution.
- **Discrepancy:** a filter of ≥10 votes leaves 12,844 anecdotes, not 32,766. If the plan needs reliable vote distributions, budget about 12.8k items, or about 2,066 if limited to dev and test.
- The anecdotes contain the full Reddit post title and body together with `post_id`. Apache-2.0 covers the code; whether it covers the redistributed Reddit text is unclear. Reddit's user agreement and later API/data terms (post-2023) restrict redistribution of user content, and Pushshift access was curtailed. A safer approach is to keep ids and labels and have users fetch the text from the AI2 tarball rather than re-hosting it. This is my inference, not a stated term.

### Gaps
- I found no explicit data licence for the Scruples data files. Whether Apache-2.0 is meant to cover the data is unverified.
- I did not check current Reddit terms of service in this session.
