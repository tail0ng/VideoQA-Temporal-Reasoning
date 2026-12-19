# Seminar 2 — WBS 5.1 / 5.2 / 5.3

The IEEE-style seminar draft is split by section under `sections/`. Edit the assigned section file; keep `main.tex` for the preamble, abstract, author metadata, and `\input` statements. Coordinate changes to the preamble and `references.bib` through **Thành**, who also manages formatting. Add citations with their existing BibTeX keys; do not type numbered references manually.

## Team workflow

| Member | Sections |
|---|---|
| Tài | Introduction, Discussion, Conclusion |
| Thành | Related Work and formatting |
| Khoa | Methodology |
| Kiệt | Experimental Setup and Results |

Sections can overlap; coordinate wording and claims with the relevant section owner before editing shared content.

1. Start a personal branch from the latest paper branch, for example `git switch -c paper/your-name-section`.
2. Edit the assigned `paper/sections/*.tex` file. Keep changes to `main.tex` and `references.bib` coordinated through Thành.
3. Commit and push your branch, then open a pull request targeting the paper branch. Ask reviewers to check citations, placeholders, and consistency across sections.
4. Avoid putting generated LaTeX auxiliary files or datasets in the PR.

## PDF preview

The `Build paper PDF` GitHub Actions workflow runs when files under `paper/` change in a push or pull request. Open the workflow run, then download the **paper-pdf** artifact from its Artifacts section. It compiles `main.tex` and its `references.bib`; it does not deploy or publish the paper. A successful artifact is a build preview, not confirmation that the research results or submission requirements are complete.

## Draft status

`main.pdf` is a compiled eight-page IEEE-style seminar draft. The full-benchmark
results are verified by `scripts/verify_paper_results.py`. The pilot and
full-proposal scopes remain distinct. See `REFERENCE_AUDIT.md`,
`WBS_5.1_DECISION.md`, and `FINAL_REVIEW.md` for external-submission items that
still require human confirmation.

The source-paper audit is recorded in `citation_audit.md`; source PDFs remain
outside the repository.

## Local build and pipeline figure

From `paper/`, compile the draft with `latexmk -pdf main.tex`. The pipeline
figure is included as `figures/pipeline_revised.png` and uses repository-relative
paths. The four revised figures are `pipeline_revised.png`,
`input_configurations_revised.png`, `contrast_pair_revised.png`, and
`qualitative_error_revised.png`. The original PNG files remain in the same
directory. Run `python figures/build_revised_figures.py` to regenerate the
revised figures.
