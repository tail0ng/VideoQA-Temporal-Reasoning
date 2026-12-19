# WBS 5.3 – Reference audit

## Sources and scope

- The uploaded Literature Review Matrix contains **15 numbered rows** (some sparse); not all have complete authors, DOI or publication details.
- The uploaded Seminar 1 proposal contains **18 numbered bibliographic entries** in Section 9 (pp. 15–16). To avoid missing key works cited in the proposal, `references.bib` includes all 18, not just the 15 matrix rows.
- Bibliographic metadata in `references.bib` is based on the proposal. Where the proposal provides only an abbreviated author list, `and others` is kept: **do not treat this as final publisher-verified metadata**.

## Verified metadata

- Crossref confirms `dong2026leadqa` as a 2027 Springer chapter, first published
  online on 19 July 2026.
- Crossref confirms `tang2026survey` as IEEE Transactions on Circuits and
  Systems for Video Technology, volume 36, issue 2, pages 1355--1376, 2026.
- Crossref confirms `ok2026tempcore` as EMNLP 2026, pages 2880--2901.
- Crossref confirms `nie2024slowfocus`, `wang2026xvqa`, and `liu2024tempcompass`.
- arXiv metadata confirms `bai2025qwen`, `chen2024internvl`,
  `zhou2024survey`, and `ayyubi2026enter`.
- `and others` no longer appears in the active `references.bib`.
- `paper/citation_audit.md` records the external paper archive, official
  publisher/arXiv metadata checks, compared pages, and manuscript placements.
- Added verified entries for SlowFocus, DToMA, TempCore, MRVQA, Park
  multimodal explanations, ENTER, and the 2024 video-LLM survey.
- The active bibliography now contains verified entries for VideoQA surveys,
  temporal grounding, spatial tiling, dynamic resolution, TempCompass,
  TempCore, and explainable/event-graph reasoning.
- The active bibliography intentionally excludes entries not cited by the
  current manuscript.

## Items needing human verification before external submission

1. The matrix rows and proposal citations are not a one-to-one numbered list;
   rely on unique BibTeX keys, not matrix row numbers.
2. **IEEE/ICME page limit**: 2027 initial author instructions state six pages
   including references. The draft may need trimming after results/figures are
   inserted; recheck final author kit and anonymous-submission rules.
3. Check the institution's and target venue's policies about AI-assisted
   writing/disclosure before external submission.

## Citation strategy

Use `\\cite{key}` in LaTeX; compile via `pdflatex → bibtex → pdflatex → pdflatex`. Do not type manually numbered `[1]` citations. References are automatically ordered by citation occurrence in the IEEE style.
