# release/

Drafts for the TypedMoral public release. Nothing here has been uploaded. No data, outputs, paper or analysis code was changed to produce these files.

## Contents

| File | What it is |
|---|---|
| `DATASET_CARD.md` | Hugging Face dataset card for TypedMoral v0.1 (2,010 items), built from `data/DATASHEET.md`, `data/LICENCES.md`, the frozen item file and the spec |
| `REPRODUCE.md` | Steps from raw downloads to every table, figure and the compiled paper, with seeds, hardware, runtimes, cache use and the parts that need an API |
| `licence_requests/moral_machine_osf.md` | Email draft to the Moral Machine authors |
| `licence_requests/moca.md` | Email draft to the MoCa authors |
| `licence_requests/scruples.md` | Email draft to the Scruples authors (covers ANECDOTES and DILEMMAS) |

## Licence status per source

| Source | Items | Licence | Status | Public text now |
|---|---|---|---|---|
| MoralExceptQA | 148 | CC BY-NC-SA 4.0 | Allowed with attribution, NC, SA | Yes |
| MoCa | 62 | None, website "All rights reserved" | Unresolved | No, ids, counts, tags only |
| Moral Machine | 900 | None on OSF | Unresolved | Aggregates and generated text only, pending confirmation |
| Scruples ANECDOTES | 500 | None for data, Reddit-origin text | Unresolved | No |
| Scruples DILEMMAS | 400 | None for data | Unresolved | No |

## Owner checklist

1. Fill in author email addresses and your affiliation in the three drafts, send them, and record the answers in `DATASET_CARD.md` section 2 and `data/LICENCES.md`.
2. Decide the licence for TypedMoral's own annotations and code.
3. Decide the Moral Machine release (aggregates plus generated text) while the OSF licence is open.
4. Write the MoCa loader and the Scruples reconstruction script. They are promised in the card and are not in the repository yet.
5. Build the public jsonl: drop `state` (and Scruples action text in `options`) for sources without permission, keep ids and counts. Verify with a script that no unlicensed text is present before upload.
6. Decide what cached outputs and rendered prompts ship. They embed source text, and `outputs/` is untracked in git.
7. Run the second-annotator tagging check (`data/interim/tagging_sheet.csv`, `scripts/tag_agreement.py`) and state Cohen's kappa in the card. MoCa tags are provisional until then.
8. Jev (`jev-1.13.0`) and the frontier System Two models were not run. Either run them with the owner's go-ahead after a cost estimate, or state clearly in the paper and card that they were not.
9. Check the card's claim that the OSF project id is 3hvt2 (the spec says osf.io/wt6mc, which is the ReadMe file) and that the MoCa "testing only" statement quoted in `specs.md` is not found in the sources read.
10. Fill the citation (currently `[anonymised]`), contact, and the `license_link` in the card header.
11. Confirm the Moral Machine ingest order in `REPRODUCE.md` step 2.
12. Check the Reddit terms for the Scruples text before releasing any of it.
