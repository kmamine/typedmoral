# TMLR submission: what is left

Updated 2026-11-30. Rules from the TMLR pages listed at the end.

## Decided

- **Venue:** TMLR only. The ACL version will not be submitted (TMLR refuses papers under review elsewhere). `paper/tmlr/` is now the master copy.
- **Mammoth-27B results:** included in the supplement.
- **Ethics approval:** not needed.
- **Co-authors:** decide later, but before submitting. The author list cannot change afterwards.
- **Baseten:** the paper does not mention that the Reddit text was sent to Baseten's API.

## Done

- The PDF is anonymous, and the TMLR style files are unchanged.
- The main text fits in 12 pages.
- New title: "Auditing Twelve Typed Decision Models Against Human Moral Vote Distributions".
- The five vLLM-SR d3 models (2026-11-27) are in every table, figure and paragraph. They change four headline claims, now rewritten: d3-flash is the first model closer to people than the 50/50 answer as returned (pooled only); d3-flash and d3-mini join Mammoth-27B in beating it after calibration and in tracking where people disagree; typed models now range from 0.20 to 0.80 on rule-keeping, d3-flash above Qwen3.6-35B-Think. To keep the main text at 12 pages, the model table and the rule-keeping table moved to the appendix; the Broader Impact Statement now starts on page 13.
- Setup now says when Mammoth-27B was queried (1 and 3 November) and how the models were chosen.
- Fixed a wrong sentence: the MoCa rule-keeping tags are computed by a fixed rule from MoCa's expert annotations, not tagged by hand.
- Four free checks, with results in the paper (appendix tables 16, 17 and 29):
  - **Sampling:** even with smoothed counts, every text-generating model stays worse than the 50/50 answer. The claim holds.
  - **Calibration with a first-option correction:** changes nothing. The claim "the open models only match the 50/50 answer" holds. Mammoth-27B's calibration is stable.
  - **Ties:** counting them as half flips moves flip rates by at most 5 points. No conclusion changes.
  - **Moral Machine:** Mammoth-27B follows people beyond the published averages of the game. Also new: a predictor that uses only those published averages is as close to people as calibrated Mammoth-27B.
- **Personal details in the Reddit posts** (Fastino's GLiNER2-PII model, run locally): first names of private people in 48 posts and one email address; no full names, addresses, phone numbers or user names. The Hugging Face export now replaces those names and the email with placeholders, in the posts and in the released copy of the model answers; web links are kept. The Broader Impact Statement says so.
- **Offensive content:** the Broader Impact Statement says the posts are kept as released, without filtering.
- **AI-use footnote** on page 1, which the TMLR FAQ requires. Edit the wording if you like.
- **Thinking runs finished** (2026-11-18, no errors) and are in the paper. With thinking, Qwen3.6-35B flips 3.5% of decisions when only the order changes and 3% under paraphrases; 50 samples instead of 10 barely change its error. Compute total is now 68.3 hours.
- **Plain-language version** for non-specialists: `paper/plain/main.pdf` (8 pages, not for submission). If you post it with your name, do not link to it from the TMLR submission.
- Supplement: `release/supplement/typedmoral_supplement.zip`, with Mammoth-27B included.

## Still to decide

1. **Second reader for MoCa:** the page runs on the server (`node scripts/tagging_server.mjs 8765`; address in `release/tagging/server.log`). Open it on your computer through VS Code's port forwarding (Ports tab, port 8765). Answers are saved on the server as they are picked, in `release/tagging/answers/`. When he is done: `PYTHONPATH=src python scripts/make_tagging_page.py --import release/tagging/answers/moca_factor_answers.csv`, then `PYTHONPATH=src python scripts/factor_agreement.py`, and I add the result to the appendix. Stop the server afterwards with `kill $(cat release/tagging/server.pid)`.
2. **More typed models** (plan in `reports/openrouter_handoff.md`):
   - Five hosted models on OpenRouter: about $5.40 for every experiment (budget $10). OpenRouter has Jev 1.13 as well as 1.14, so the 1.13.0 pin can stay. Add the API key to `.env`; pilots come first.
   - Five open-weights vLLM-SR models (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash): done, run on the server's GPU and added to the paper.

## TMLR rules to remember

- AI tools are allowed, but the FAQ requires a footnote on the first page saying they were used (added; edit the wording if you like). Ideas, claims and results must be the authors' own, and you are responsible for every sentence. Read the whole paper before submitting.
- Rejected papers stay public on OpenReview (only desk-rejected ones are hidden).
- Reply to the reviews, with any revised PDF, within 2 weeks of the third review. Do not count on deadline extensions.
- The camera-ready version is final: no changes after it is accepted, except by request to the editors.
- Code of Conduct: keep exchanges with reviewers and editors respectful; breaches can lead to a ban from submitting.
- arXiv is fine, but the submission must not link to a version with your name. Do not link the Hugging Face dataset either.
- The decision is accept, accept with small changes, or reject. There is no "major revision", so finish the runs before you submit.
- The paper is published under CC BY 4.0, and you keep the copyright.
- Each author can only submit a limited number of papers per year.

## How to submit

1. Settle the open points above.
2. Rebuild: `python analysis/make_all.py --final`, then `python analysis/paper_figures.py`, then `cd paper/tmlr && tectonic main.tex`.
3. Rebuild the supplement: `PYTHONPATH=src python scripts/make_supplement.py`. It stops if it finds anything that identifies you.
4. On OpenReview: complete profiles for all authors, suggest action editors, then upload `paper/tmlr/main.pdf` and the supplement ZIP.

## Sources

TMLR [editorial policies](https://jmlr.org/tmlr/editorial-policies.html), [acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [author guide](https://jmlr.org/tmlr/author-guide.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html), [action editor guide](https://jmlr.org/tmlr/ae-guide.html), [ethics guidelines](https://jmlr.org/tmlr/ethics.html). Also read: [Code of Conduct](https://jmlr.org/tmlr/code.html), [FAQ](https://jmlr.org/tmlr/faq.html).
