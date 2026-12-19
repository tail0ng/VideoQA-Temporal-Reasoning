# Final scientific review

## Review scope

The review covered the full 1,580-question GPU BF16 run, the 40-question
pilot, the paper sections, figures, citations, and the LaTeX/PDF build.

## Critical issues

None found in the verified result chain. The raw predictions, per-question
join, summary, paired tests, and contrast-pair summaries agree.

## Major issues found and handled

1. **Stale full-benchmark claims and pilot-only wording**
   - The manuscript now uses 1,580 questions, 410 video variants, 5 temporal
     aspects, 5 configurations, and 7,900 inferences.
   - The 40-question pilot remains a supplementary reproducibility check.

2. **Unsupported causal wording**
   - Explanations of temporal attention dilution, motion fragmentation, and
     forward-prior collapse are presented as hypotheses, not proven causes.

3. **Author placeholder**
   - The internal phrase "affiliation and author order to confirm" was removed
     from the PDF.

4. **Reference metadata and internal notes**
   - `dong2026leadqa` and `tang2026survey` were checked against official
     metadata; internal notes and `and others` were removed from the current
     bibliography.

5. **Page-limit and figure layout**
   - The manuscript was compiled to 8 pages after removing layout hacks and
     restoring verified citations.
   - The four prepared PNG figures are cited, labeled, and visually checked.

6. **Source-paper citation supplement**
   - Twelve PDFs in `D:\temp\ppnckh\paper_ppnckh` were extracted and
     checked against the current manuscript and Git history.
   - Verified citations were restored for temporal grounding, dynamic token
     allocation, explainability, and event-graph reasoning.
   - The active bibliography now contains 19 verified entries.
   - The source audit is recorded in `paper/citation_audit.md`.

## Minor issues found and handled

- The pipeline figure was switched from the damaged PDF to the reviewed PNG.
- Figure captions were made explicit and English academic captions were used.
- The final PDF was rendered and inspected page-by-page.
- A lightweight result verifier now checks raw row counts, summary accuracy,
  token matching, invalid-answer handling, McNemar values, and contrast pairs.

## Issues not independently verifiable

- The exact official ICME 2027 author kit and anonymous submission policy must
  be rechecked before external submission.
- The institution's AI-assistance disclosure policy must be checked.
- The current author order and affiliation are retained from repository
  evidence; no external confirmation was available.

## Questions a reviewer may ask

- Why does B lose despite adding crops?
  - The paper reports the measured deficit and frames dilution, fragmentation,
    and forward-prior bias as hypotheses rather than proven mechanisms.
- Why is C_prime preferred over A?
  - C_prime has a non-significant overall gain and higher latency; A remains
    the efficiency default.
- Why does the 40-question subset differ?
  - The paper explicitly describes the ceiling and small-sample masking.
- How is the invalid text-only answer handled?
  - It is retained as invalid and scored incorrect, not dropped.

## Final readiness

**READY FOR SUBMISSION CHECK** for repository completion and internal review.
External submission still requires the human confirmations listed above.
