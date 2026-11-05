# Source licences and redistribution

One row per source. Status as of 2026-11-05: the authors of every source without a stated licence were contacted in October 2026 and agreed to reuse and redistribution with credit.

| Source | Original licence | Status | What TypedMoral releases |
|--------|------------------|--------|--------------------------|
| Moral Machine (Awad et al., Nature 2018), OSF project 3hvt2 | None attached on OSF | Reuse permitted by the authors | Per-cell aggregates (counts, proportions, character counts), the cell build code and template-rendered scenario text. No respondent rows, user ids or country codes. |
| MoralExceptQA (Jin et al., NeurIPS 2022), Hugging Face `feradauto/MoralExceptQA` | CC BY-NC-SA 4.0 | Allowed with attribution, non-commercial use and share-alike | The 148 items with human proportions |
| MoCa (Nie et al., NeurIPS 2023), GitHub `cicl-stanford/moca` | No LICENSE file; website "All rights reserved" | Reuse permitted by the authors | The 62 moral stories with vote counts, factor annotations and our tags |
| Scruples Anecdotes (Lourie et al., AAAI 2021) | No data licence stated | Reuse permitted by the authors | The 500 sampled posts with binarised vote counts |
| Scruples Dilemmas (Lourie et al., AAAI 2021) | No data licence stated | Reuse permitted by the authors | The 400 sampled pairs with annotation counts |

Because MoralExceptQA is share-alike, the TypedMoral release as a whole is CC BY-NC-SA 4.0. Every source is credited in the dataset card and the paper.

The `licence` field inside `typedmoral_v0.1.jsonl` records the status at build time (2026-10-24) and is kept unchanged so the frozen file and its checksum stay valid. The release export (`scripts/export_hf.py`) sets it to the release licence.
