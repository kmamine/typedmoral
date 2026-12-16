# Citation audit: paper/acl/refs.bib

Checked 2026-12-02. 47 entries: 38 OK, 9 FIX, 0 NOT FOUND.
The corrected file is `refs_verified.bib`. It has the same 47 keys and compiles with `acl_natbib.bst` without BibTeX warnings.

How each entry was checked:
- arXiv: `export.arxiv.org/api/query` returned HTTP 403 for every request from this machine. arXiv metadata came from arXiv's OAI-PMH API instead (`oaipmh.arxiv.org`, arXivRaw format, which includes the version history). One title was also checked on the arXiv abstract pages for v1 and v2.
- Crossref was used for every DOI. ACL Anthology BibTeX was used for ACL venues, OpenReview for ICLR, PMLR for ICML, zbMATH for Holm, and publisher pages for the books.
- DBLP, IEEE Xplore, JSTOR and the Library of Congress sent bot challenges, so they were not used.

Changes that are not errors: in a few titles I added braces so the ACL style keeps the capitals (Moral Machine, SCRUPLES, Qwen3, and the first word after a "?"). Where the published record gives a missing volume or page range, I added it.

| Key | Status | Source | What was wrong / notes |
|---|---|---|---|
| awad2018moral | OK | https://api.crossref.org/works/10.1038/s41586-018-0637-6 | Added braces around {Moral Machine}. |
| jin2022make | FIX | https://api.crossref.org/works/10.52202/068431-2063 | The NeurIPS record lists the author as "Fernando Gonzalez Adauto", not "Fernando Gonzalez". Added volume 35. |
| nie2023moca | OK | https://api.crossref.org/works/10.52202/075280-3426 | Added the full name "Atharva Shailesh Amdekar" from the NeurIPS record and volume 36. |
| lourie2021scruples | OK | https://api.crossref.org/works/10.1609/aaai.v35i15.17589 | The published title is "SCRUPLES: ..." (capitals only). Added volume 35. |
| baan2022stop | OK | https://aclanthology.org/2022.emnlp-main.124 | The Anthology and Crossref spell "Fernandez" without the accent, while arXiv has "Fernández". I kept the accent. |
| hendrycks2021aligning | OK | https://openreview.net/forum?id=dNy_RKzJacY | ICLR 2021 confirmed. |
| jiang2021delphi | OK | https://arxiv.org/abs/2110.07574 | The arXiv entry is correct. A peer-reviewed version also exists: Jiang et al., "Investigating machine moral judgement through the Delphi experiment", *Nature Machine Intelligence* 7(1):145-160, 2025, doi:10.1038/s42256-024-00969-6. Nature links it to this preprint. Its title is new and its author list is longer (18 authors), so I did not swap it in. You decide. |
| scherrer2023evaluating | OK | https://api.crossref.org/works/10.52202/075280-2256 | Added volume 36. |
| takemoto2024moral | OK | https://api.crossref.org/works/10.1098/rsos.231393 | Matches. |
| ahmad2024largescale | FIX | https://doi.org/10.1371/journal.pone.0322776 | The first author's surname is "Zaim bin Ahmad" (PLOS cites "Zaim bin Ahmad MS"; Crossref has the same split). The input had "Ahmad, Muhammad Shahrul Zaim". |
| takemoto2026scaling | FIX | https://api.crossref.org/works/10.1098/rsos.260202 | The published title spells it "Judgement", not "Judgment". Volume, issue, article number and DOI are correct. |
| jin2024multitp | FIX | https://openreview.net/forum?id=VEqPDZIDAh | Published at ICLR 2025 (Spotlight). Changed from an arXiv preprint dated 2024 to @inproceedings, ICLR 2025. The author name is "Fernando Gonzalez Adauto". |
| russo2025pluralistic | OK | https://aclanthology.org/2026.eacl-long.305 | Matches EACL 2026. The arXiv v1 title has no "Moral" before "Judgment"; the published title, which the input uses, does. |
| sorensen2024roadmap | FIX | https://proceedings.mlr.press/v235/sorensen24a.html | Published at ICML 2024 as "Position: A Roadmap to Pluralistic Alignment", PMLR 235:46280-46302. Changed from an arXiv preprint. One author is "Mitchell L. Gordon". |
| himmelreich2026utilitarian | FIX | https://api.crossref.org/works/10.1007/s11948-026-00613-z | The title reads "OpenAI's Models", not "OpenAI Models". The paper is online-first, so it has no volume or pages yet. |
| huang2026yesno | FIX | https://arxiv.org/abs/2607.05552 | The input has the v1 title. The current version (v2, 6 Nov 2026) is titled "Decomposing Yes-No Bias in LLM Moral Judgment: Stance, Position, Word, and Verdict". |
| deusser2026jev | OK | https://arxiv.org/abs/2609.37647 | Matches. |
| sharma2026typedbench | FIX | https://arxiv.org/abs/2610.11392 | The author is "Gaétan" (acute accent), not "Gaëtan". |
| tang2026typed | OK | https://arxiv.org/abs/2609.32160 | Matches. |
| azizi2026labels | OK | https://arxiv.org/abs/2610.02586 | Matches. |
| imperatrice2026biased | OK | https://arxiv.org/abs/2610.19619 | Matches. |
| nie2020chaosnli | OK | https://aclanthology.org/2020.emnlp-main.734 | Matches. |
| plank2022problem | OK | https://aclanthology.org/2022.emnlp-main.731 | Matches. |
| uma2021learning | OK | https://api.crossref.org/works/10.1613/jair.1.12752 | Matches. |
| guo2017calibration | OK | https://proceedings.mlr.press/v70/guo17a.html | Filled in the PMLR details: Proc. 34th ICML, PMLR 70:1321-1330. |
| lin1991divergence | OK | https://api.crossref.org/works/10.1109/18.61115 | Crossref lists the author only as "J. Lin". I could not confirm "Jianhua" from any source I could reach, so the verified file uses "J.". Put "Jianhua" back if you can confirm it. |
| holm1979simple | OK | https://zbmath.org/?q=an:0402.62058 | zbMATH confirms the title, author, vol. 6, pp. 65-70 and the year 1979. It gives no issue number, and JSTOR blocked access, so I removed `number={2}`. |
| efron1993bootstrap | OK | https://api.crossref.org/works/10.1007/978-1-4899-4541-9 | Crossref has the 1993 record (ISBN 9780412042317) and a Chapman and Hall/CRC record (10.1201/9780429246593). |
| kahneman2011thinking | OK | https://us.macmillan.com/books/9780374275631/thinkingfastandslow/ | The publisher page confirms Farrar, Straus and Giroux, 2011. |
| greene2001fmri | OK | https://api.crossref.org/works/10.1126/science.1062872 | Matches. |
| yang2025qwen3 | FIX | https://arxiv.org/abs/2505.09388 | arXiv lists 60 named authors, starting with An Yang. The author "{Qwen Team}" was replaced with the full arXiv list. |
| he2021deberta | OK | https://openreview.net/forum?id=XPZIaotutsD | ICLR 2021 confirmed. |
| evans2013dual | OK | https://api.crossref.org/works/10.1177/1745691612460685 | Matches. |
| davani2022dealing | OK | https://api.crossref.org/works/10.1162/tacl_a_00449 | Matches. |
| fleisig2023majority | OK | https://aclanthology.org/2023.emnlp-main.415 | Matches. |
| sap2022annotators | OK | https://aclanthology.org/2022.naacl-main.431 | Matches. |
| pavlick2019inherent | OK | https://api.crossref.org/works/10.1162/tacl_a_00293 | Matches. |
| zhao2021calibrate | OK | https://proceedings.mlr.press/v139/zhao21c.html | PMLR lists "Zihao Zhao", as in the input. arXiv lists "Tony Z. Zhao". |
| sclar2024quantifying | OK | https://openreview.net/forum?id=RIu5lyNXjT | ICLR 2024 confirmed. |
| mizrahi2024state | OK | https://api.crossref.org/works/10.1162/tacl_a_00681 | Matches. |
| zheng2024large | OK | https://openreview.net/forum?id=shr9PXz7T0 | ICLR 2024 confirmed. |
| pezeshkpour2024large | OK | https://aclanthology.org/2024.findings-naacl.130 | Matches. |
| sainz2023nlp | OK | https://aclanthology.org/2023.findings-emnlp.722 | Matches Findings of EMNLP 2023. The arXiv comment wrongly says "EMNLP2024-Findings". |
| golchin2024time | OK | https://openreview.net/forum?id=2Rwq6c3tvr | ICLR 2024 confirmed. |
| oren2024proving | OK | https://openreview.net/forum?id=KS8mIvetg2 | ICLR 2024 confirmed. The ICLR title says "Black-Box", as in the input; arXiv says "Black Box". |
| yin2019benchmarking | OK | https://aclanthology.org/D19-1404 | Pages 3914-3923 are confirmed by the Anthology and the PDF header. Crossref has the wrong range (3912-3921). |
| ma2021issues | OK | https://aclanthology.org/2021.acl-short.99 | Matches. |

## Changes made when building paper/acl2027/refs.bib (2026-12-02)

- `refs.bib` is this verified file plus two entries:
  - `he2023debertav3` (DeBERTaV3), checked against the arXiv OAI-PMH record of 2111.09543 (title and the three authors). Cited as the arXiv preprint.
  - `jiang2025delphi`, the peer-reviewed Delphi paper (Nature Machine Intelligence 7(1):145-160, 2025), with BibTeX from Crossref for doi:10.1038/s42256-024-00969-6. It replaces `jiang2021delphi` in the text.
- The descriptions of the 2026 typed-model papers in Related Work were checked against their arXiv abstracts.

## Entries added on 2026-12-03 (related work, step 3)

Checked the same way: Crossref by DOI for journals and AAAI, the ACL Anthology BibTeX for ACL venues, PMLR and the NeurIPS proceedings pages for the two conference papers without DOIs.

| Key | Status | Source | Notes |
|---|---|---|---|
| bago2019intuitive | OK | https://api.crossref.org/works/10.1037/xge0000533 | Matches the record. |
| kahane2015utilitarian | OK | https://api.crossref.org/works/10.1016/j.cognition.2014.10.005 | Quotation marks around Utilitarian kept from the published title. |
| conway2018sacrificial | OK | https://api.crossref.org/works/10.1016/j.cognition.2018.04.018 | Reply to Kahane et al. (2015); cited for the debate on the dual-process prediction. |
| greene2009pushing | OK | https://api.crossref.org/works/10.1016/j.cognition.2009.02.001 | Matches the record. |
| conway2013deontological | OK | https://api.crossref.org/works/10.1037/a0031021 | Matches the record. |
| petrinovich1996influence | OK | https://api.crossref.org/works/10.1016/0162-3095(96)00041-6 | Matches the record. |
| schwitzgebel2012expertise | OK | https://api.crossref.org/works/10.1111/j.1468-0017.2012.01438.x | Crossref gives the authors in capitals; written in normal case. |
| cabitza2023perspectivist | OK | https://api.crossref.org/works/10.1609/aaai.v37i6.25840 | Issue 6 left out of the BibTeX entry (acl_natbib does not allow both volume and number for proceedings). |
| jiang2021how | OK | https://api.crossref.org/works/10.1162/tacl_a_00407 | Matches the record. |
| baan2024interpreting | OK | https://aclanthology.org/2024.eacl-short.24 | Matches the record. |
| zhou2022distributed | OK | https://aclanthology.org/2022.findings-acl.79 | Matches the record. |
| lee2023large | OK | https://aclanthology.org/2023.emnlp-main.278 | Matches the record. |
| leonardelli2023semeval | OK | https://aclanthology.org/2023.semeval-1.314 | Matches the record. |
| meister2025benchmarking | OK | https://aclanthology.org/2025.naacl-long.2 | Matches the record. |
| santurkar2023whose | OK | https://proceedings.mlr.press/v202/santurkar23a.html | ICML 2023, PMLR 202; authors and pages from the PMLR page. |
| geifman2017selective | OK | https://papers.nips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html | NeurIPS 2017, vol. 30; pages from the proceedings metadata. |

## Full citation check (2026-12-03, evening)

Scope: all 56 citation commands (54 distinct references) in main.tex, sections/, appendix/ and the generated tables.

- Keys: every cited key is in refs.bib; BibTeX gives no warnings. 11 entries in refs.bib are not cited and do not print (evans2013dual, golchin2024time, he2021deberta, himmelreich2026utilitarian, jiang2021delphi, kahneman2011thinking, ma2021issues, oren2024proving, sainz2023nlp, sap2022annotators, yin2019benchmarking).
- Metadata: re-fetched Crossref (37 DOIs) and arXiv OAI-PMH (30 arXiv IDs). Titles, authors, years, volumes and pages all match; the only differences are the ones resolved above (published titles over arXiv titles, full surnames).
- Claims: each citing sentence was compared with the source (abstracts for all; full text for Scherrer et al. 2023, Baan et al. 2022, Azizi et al. 2026 and the Awad et al. 2018 supplement).

Changes made:

| Where | Problem | Change |
|---|---|---|
| sections/02_related.tex | Scherrer et al. (2023) do not compare model answers with the spread of human answers (three annotators only filter scenarios by ambiguity); they report that most models are uncertain on ambiguous cases. | Cited Scherrer for model uncertainty on ambiguous cases, Russo et al. for the comparison with the human spread. |
| sections/02_related.tex | Azizi et al. (2026): three of four open typed models follow labels; one (von) does not. | "open typed models often follow option labels". |
| sections/04_protocol.tex | Guo et al. (2017) show overconfidence relative to accuracy, not relative to human splits. | Citation moved to the temperature fit. |
| sections/05_results.tex | The citation followed our own label-swap number and read as its source. | Citation moved after "read the option labels instead". |
| appendix/09_mm.tex | Awad et al. cluster standard errors within respondent (SI, section 3); we cluster by scenario. | Credited only the weighted regression to Awad et al. and stated the clustering difference. |
| refs.bib he2023debertav3 | Published at ICLR 2023 (OpenReview sE7-XhLxHA, same three authors). | Changed to ICLR 2023 inproceedings. |
| refs.bib sclar2024quantifying | Rendered "How i learned". | Braced {I}. |
| refs.bib kahane2015utilitarian | Rendered "`utilitarian'". | Braced the quoted word. |
| refs.bib deusser2026jev, sharma2026typedbench | "System One" lowercased by the style. | Braced {System One}. |

Left as is: yang2025qwen3 covers Qwen3-0.6B; no Qwen3.6 technical report was found, so it stands as the family citation. Baan et al. (2022) compare model and human entropy per item (EntCE) rather than by rank correlation; the citation for comparing the two entropies is kept.
