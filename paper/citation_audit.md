# Citation source audit

This audit records the papers checked for the citation supplement. The source
PDFs remain in `D:\temp\ppnckh\paper_ppnckh` and were not copied into Git.

## External paper archive

| Citation key | Source PDF | Metadata / pages checked | Manuscript use | Status |
|---|---|---|---|---|
| `zhong2022video` | `[2022][Zhong] Video Question Answering - Datasets, Algorithms and Challenges.pdf.pdf` | Abstract pp. 1–2; task taxonomy and spatio-temporal challenges pp. 2–5 | Related Work: VideoQA taxonomy and temporal/spatial challenges | Verified |
| `jeshmol2024survey` | `[2024][Jeshmol][Video_Question_Answering_A_Survey_of_the_State_of_the_Art].pdf` | Abstract and Sections 1–2; DOI 10.1016/j.jvcir.2024.104320 | Related Work: survey scope and VideoQA framework | Verified |
| `liu2024tempcompass` | `[2024][Liu] TempCompass - Do Video LLMs Really Understand Videos.pdf` | Abstract pp. 1–2; benchmark structure pp. 3–5; conflicting pairs pp. 4–5 | Introduction, Related Work, Methodology, Experimental Setup | Verified |
| `nie2024slowfocus` | `[2024][Nie] SlowFocus - Enhancing Fine-grained Temporal Understanding in Video LLM.pdf` | Abstract and Introduction pp. 1–3; sampling/token trade-off and query-guided temporal segment | Introduction, Related Work, Methodology, Discussion | Verified |
| `zhou2024survey` | `[2024][Zhou] A Survey on Generative AI and LLM for Video Generation, Understanding, and Streaming.pdf` | Abstract and Sections I–III; temporal reasoning and multimodal understanding challenges | Related Work: broader video-LLM context | Verified |
| `park2018multimodal` | `[2018][Park] Multimodal Explanations - Justifying Decisions and Pointing to the Evidence.pdf` | Abstract pp. 1–2; complementary visual pointing and textual justification | Related Work: evidence use and explanation | Verified |
| `li2025mrvqa` | `[2025][Li] Multimodal Rationales for Explainable Visual Question Answering.pdf` | Abstract and Introduction pp. 1–2; DOI 10.1109/CVPRW67362.2025.00024 | Related Work: multimodal rationales | Verified |
| `ok2026tempcore` | `[2025][Ok] TempCore - Are Video QA Benchmarks Temporally Grounded.pdf` | Abstract pp. 1–2; Related Work pp. 2–3; FSS/LIS/TPI pp. 7–8 | Related Work and Discussion: temporal grounding and sensitivity | Verified |
| `tran2025densification` | `[2025][Tran] Spatio-Temporal Input Densification for Efficient and Robust Open-Domain Video Question Answering.pdf` | Abstract pp. 1–2; temporal expansion and spatial tiling pp. 3–4 | Introduction, Related Work, Methodology | Verified |
| `yuan2025dtoma` | `[2025][Yuan] DToMA - Training-free Dynamic Token Manipulation for Long Video Understanding.pdf` | Abstract and Introduction pp. 1–3; keyframe reorganization, uncertainty injection, early exit | Introduction, Related Work, Methodology | Verified |
| `ayyubi2026enter` | `[2026][Ayyubi] ENTER - Event Based Interpretable Reasoning for VideoQA.pdf` | Abstract and Introduction pp. 1–2; event graph and temporal/causal/hierarchical relations | Related Work: interpretable event-graph reasoning | Verified |
| `wang2026xvqa` | `[2026][Wang] Explainable Visual Question Answering - A Survey on Methods, Datasets and Evaluation.pdf.pdf` | Abstract and Introduction pp. 1–2; rationale taxonomy and evaluation | Related Work: explainability taxonomy | Verified |

## Official online metadata checked

These entries were not present as source PDFs in the external archive, so
metadata was checked against official publisher, Crossref, or arXiv records:

| Citation key | Official source | Verified metadata | Manuscript use |
|---|---|---|---|
| `tang2026survey` | Crossref DOI 10.1109/TCSVT.2025.3566695 | IEEE TCSVT 36(2), pp. 1355–1376, 2026 | Related Work |
| `bai2025qwen` | arXiv 2502.13923 | Qwen2.5-VL Technical Report, 2025 | Introduction and Methodology |
| `chen2024internvl` | arXiv 2404.16821 | InternVL 1.5 technical report, 2024 | Related Work |
| `ko2023large` | Crossref DOI 10.18653/v1/2023.emnlp-main.261 | EMNLP 2023, pp. 4300–4316 | Related Work |
| `xiao2024trust` | Crossref DOI 10.1109/CVPR52733.2024.01254 | CVPR 2024, pp. 13204–13214 | Related Work |
| `buch2022revisiting` | Crossref DOI 10.1109/CVPR52688.2022.00293 | CVPR 2022, pp. 2917–2927 | Related Work |
| `dong2026leadqa` | Crossref DOI 10.1007/978-981-92-3429-5_9 | Springer LNCS 16653, pp. 103–114, 2027; first online 2026 | Related Work |

## History check

The current manuscript was compared with the prior full-benchmark and
reference changes at commits `2f72ec6`, `bc6e3d2`, `a2af225`, and
`e142fd5`. The historical Related Work contained additional citations for
temporal grounding, dynamic token allocation, explainability, and event graph
reasoning. The current supplement restores only entries supported by the
external PDFs or official metadata and keeps the full-benchmark 1,580-question
scope unchanged.

## Verification outcome

- No source PDF was copied into the repository.
- No raw experimental data or prediction was changed.
- All added citations are cited in the manuscript.
- Metadata was standardized to IEEE-compatible BibTeX fields.
- The final build and visual PDF review were completed after this source audit.
