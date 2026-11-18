# TMLR submission: what is left

Checked on 2026-11-18. Rules from the TMLR pages listed at the end.

## Done

- The PDF is anonymous: no names, links or metadata that identify you.
- The TMLR style files are unchanged (TMLR rejects papers that change them).
- The main text fits in 12 pages, so reviewers get the normal 2 weeks.
- The Broader Impact Statement is there.
- The paper says which dataset owners gave permission.
- The anonymous supplement is built: `release/supplement/typedmoral_supplement.zip` (39 MB, limit 100 MB). It contains the code, data and per-item results, and it reruns all analysis tables.

## Decisions for you

1. **Mammoth-27B results in the supplement.** Left out for now, because Mammoth-27B is a private model. Without them, the supplement cannot rebuild the paper figures, and the paper's claim that "the code regenerates every number" is not fully true. If Baseten allows it, I add them back with one command.
2. **No ACL at the same time.** TMLR refuses papers that are also under review at a conference. Also confirm that no earlier version was submitted anywhere.
3. **Co-authors.** The author list cannot change after you submit. Decide first, especially if a colleague does the second tagging (fix 8).
4. **Data questions on the ethics form.**
   - Nobody checked the Reddit stories for names or other personal details. I can run a quick local scan.
   - The paper does not say whether offensive text was filtered. Suggested answer: the text is kept as released, because that is what people judged.
   - The Reddit text was sent to Baseten's API. Decide whether to say so.
   - Ask your institution whether reusing public vote data needs ethics approval.
5. **OpenReview form.** Every author needs a complete profile. You also suggest action editors (editors who know evaluation, NLP or calibration) and give funding and conflicts.

## Weak spots reviewers will find

TMLR's main question is: does the evidence support every claim? Five claims are weak today.

| Claim in the paper | Problem | Fix |
|---|---|---|
| Every model is overconfident | For the text-generating models, probabilities come from only 10 answers, which makes them look more confident than they are | 1 |
| Once calibrated, the small open models only match the 50/50 answer | Our calibration cannot remove a preference for the first option | 2 |
| Thinking makes Qwen3.6-35B stable to rewording | We never tested order alone or paraphrases on this model | 5 |
| The title speaks of typed models in general | We tested six small open models and one hosted model, and not Jev | 4 |
| The code regenerates every number | Not true while the Mammoth-27B results are left out | 3 |

## Proposed fixes

**Free (no model calls, about one day for all of them):**

- **Fix 1, sample-size check.** Recompute the generative models' scores with smoothed counts, and estimate how much 10 answers inflate the error. One table, one sentence.
- **Fix 2, better calibration.** Add a correction for the first-option preference, fitted on the dev items only. This also shows how stable Mammoth-27B's calibration is.
- **Fix 3, Mammoth-27B dates.** Say when it was queried (1 and 3 November) and which deployments answered.
- **Fix 4, narrower title.** For example "Auditing Seven Typed Decision Models Against Human Moral Vote Distributions", plus one sentence on how the models were chosen.
- **Fix 6, ties.** When the 10 answers split 5 to 5, count half a flip instead of leaving the item out.
- **Fix 7, Moral Machine check.** Test whether Mammoth-27B knows more than the published averages of the game.

**Needs a colleague (about one hour):**

- **Fix 8, second tagger** for the 34 MoCa stories, to report agreement between two people.

**Needs the shared vLLM server (a 50-item pilot first):**

- **Fix 1b.** 40 extra answers per question on the dev items. About 3 minutes, or 1.4 hours with thinking.
- **Fix 5.** Order and paraphrase runs for Qwen3.6-35B. About 40 minutes, or 5.5 hours with thinking.

**Needs money:**

- **Fix 4b.** Two or three more hosted typed models. Your notes list many with the same interface, at a few cents per run in October prices. This is the cheapest way to answer "only one hosted model".
- **Fix 4c.** Jev itself. The price is unknown.

**Can wait for the reviewers:**

- **Fix 9.** Use the wider intervals that account for related items as the main ones.
- **Fix 10.** Retrain the positive control without Moral Machine cells similar to the test cells.

**Suggested order:** the free fixes first, then the second tagger, then the server runs, then the paid ones.

## TMLR rules to remember

- Using AI tools is allowed and need not be declared, but you are responsible for every sentence. Read the whole paper before submitting.
- Posting on arXiv is fine, but the submission must not link to a version with your name. Do not link the Hugging Face dataset either.
- The decision is accept, accept with small changes, or reject. There is no "major revision", so do the new runs before you submit.
- The paper is published under CC BY 4.0, and you keep the copyright.
- Each author can only submit a limited number of papers per year.

## How to submit

1. Decide the points above and pick the fixes.
2. Rebuild the paper: `python analysis/paper_figures.py`, then `cd paper/tmlr && tectonic main.tex`.
3. Rebuild the supplement: `PYTHONPATH=src python scripts/make_supplement.py` (add `--include-mammoth` if allowed). It stops if it finds anything that identifies you.
4. Upload `paper/tmlr/main.pdf` and the supplement ZIP on OpenReview.

## Sources

TMLR [editorial policies](https://jmlr.org/tmlr/editorial-policies.html), [acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [author guide](https://jmlr.org/tmlr/author-guide.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html), [action editor guide](https://jmlr.org/tmlr/ae-guide.html), [ethics guidelines](https://jmlr.org/tmlr/ethics.html). Not yet read: the Code of Conduct and the FAQ.
