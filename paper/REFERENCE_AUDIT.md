# WBS 5.3 – Reference audit

## Sources and scope

- The uploaded Literature Review Matrix contains **15 numbered rows** (some sparse); not all have complete authors, DOI or publication details.
- The uploaded Seminar 1 proposal contains **18 numbered bibliographic entries** in Section 9 (pp. 15–16). To avoid missing key works cited in the proposal, `references.bib` includes all 18, not just the 15 matrix rows.
- Bibliographic metadata in `references.bib` is based on the proposal. Where the proposal provides only an abbreviated author list, `and others` is kept: **do not treat this as final publisher-verified metadata**.

## Items needing human verification before external submission

1. `dong2026leadqa`: the proposal gives a 2027 Springer volume but a first-online date in 2026; the matrix lists 2025. Verify the publisher's canonical record and harmonize citation year.
2. `ok2026tempcore`: the matrix lists 2025 while the proposal cites EMNLP 2026. Confirm the final bibliographic record.
3. The `and others` entries should be expanded with the publisher-provided full author metadata before camera ready.
4. `xiao2024trust`, `buch2022revisiting`, `park2018multimodal`: add DOI if available from the official proceedings.
5. The matrix rows and proposal citations are not a one-to-one numbered list; rely on unique BibTeX keys, not matrix row numbers.
6. **IEEE/ICME page limit**: 2027 initial author instructions state six pages including references. The draft may need trimming after results/figures are inserted; recheck final author kit and anonymous-submission rules.
7. Check the institution's and target venue's policies about AI-assisted writing/disclosure before external submission.

## Citation strategy

Use `\\cite{key}` in LaTeX; compile via `pdflatex → bibtex → pdflatex → pdflatex`. Do not type manually numbered `[1]` citations. References are automatically ordered by citation occurrence in the IEEE style.
