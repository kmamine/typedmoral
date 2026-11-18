# TMLR submission: what is left

Updated 2026-11-18. Rules from the TMLR pages listed at the end.

## Decided

- **Venue:** TMLR only. The ACL version will not be submitted (TMLR refuses papers under review elsewhere). `paper/tmlr/` is now the master copy.
- **Mammoth-27B results:** included in the supplement.
- **Ethics approval:** not needed.
- **Co-authors:** decide later, but before submitting. The author list cannot change afterwards.
- **Baseten:** the paper does not mention that the Reddit text was sent to Baseten's API.

## Done

- The PDF is anonymous, and the TMLR style files are unchanged.
- The main text fits in 12 pages.
- New title: "Auditing Seven Typed Decision Models Against Human Moral Vote Distributions".
- Setup now says when Mammoth-27B was queried (1 and 3 November) and how the models were chosen.
- Fixed a wrong sentence: the MoCa rule-keeping tags are computed by a fixed rule from MoCa's expert annotations, not tagged by hand.
- Four free checks, with results in the paper (appendix tables 16, 17 and 29):
  - **Sampling:** even with smoothed counts, every text-generating model stays worse than the 50/50 answer. The claim holds.
  - **Calibration with a first-option correction:** changes nothing. The claim "the open models only match the 50/50 answer" holds. Mammoth-27B's calibration is stable.
  - **Ties:** counting them as half flips moves flip rates by at most 5 points. No conclusion changes.
  - **Moral Machine:** Mammoth-27B follows people beyond the published averages of the game. Also new: a predictor that uses only those published averages is as close to people as calibrated Mammoth-27B.
- Supplement: `release/supplement/typedmoral_supplement.zip`, with Mammoth-27B included.
- **Personal-details scan** of the 500 Reddit posts (Fastino's GLiNER2-PII model, run locally): first names in 78 posts, one email address and nine web links, no full names, addresses, phone numbers or user names. One sentence added to the Broader Impact Statement. Before the dataset goes public, mask the email and links in the released copy.
- **Plain-language version** for non-specialists: `paper/plain/main.pdf` (8 pages, not for submission). If you post it with your name, do not link to it from the TMLR submission.

## Running now (shared vLLM server)

Started 2026-11-18 at 15:22 UTC, log in `logs/qwen36_checks.log`. Without thinking, it finishes in about 20 minutes. With thinking, it takes about 9 hours more.

- 50 answers per question instead of 10, on the dev items, with and without thinking. This measures the effect of using only 10 samples directly.
- Order-only and paraphrase runs for Qwen3.6-35B, with and without thinking.

When it finishes: rerun the analysis, fill in three sentences (sampling, order and paraphrase results), rebuild the paper and the supplement.

## Still to decide

1. **Second reader for MoCa:** the page is ready at `release/tagging/moca_tagging.html` (one file, works offline). Email it to your colleague with the short note in the chat. When the answers come back: `PYTHONPATH=src python scripts/make_tagging_page.py --import <answers.csv>`, then `PYTHONPATH=src python scripts/factor_agreement.py`, and I add the result to the appendix.
2. **More hosted typed models or Jev.** $5 should be enough (see the reply in the chat). Needs API keys in `.env` and a 50-item pilot first.
3. **Remaining ethics-form question:** say that offensive text was not filtered (kept as people judged it)?

## TMLR rules to remember

- AI tools are allowed and need not be declared, but you are responsible for every sentence. Read the whole paper before submitting.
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

TMLR [editorial policies](https://jmlr.org/tmlr/editorial-policies.html), [acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [author guide](https://jmlr.org/tmlr/author-guide.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html), [action editor guide](https://jmlr.org/tmlr/ae-guide.html), [ethics guidelines](https://jmlr.org/tmlr/ethics.html). Not yet read: the Code of Conduct and the FAQ.
