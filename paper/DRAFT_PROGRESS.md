# Tiến độ bản thảo bài báo

Tài liệu này ghi trạng thái thực tế sau lần khảo sát dữ liệu và chỉnh sửa bản thảo.

## Trạng thái chung

- Branch làm việc: `paper/citation-source-supplement`
- Cơ sở: `origin/main` commit `9d44f0b`.
- Working tree: đang chứa các chỉnh sửa Giai đoạn 2; chưa commit.
- Dữ liệu thực nghiệm được kiểm tra từ ba nguồn: output local, remote branch GitHub và PDF Sheet.
- Bản thảo hiện dùng GPU BF16/A100 làm bằng chứng chính, CPU NF4 quick làm bằng chứng bổ sung.

## Tiến độ theo WBS

| WBS | Người phụ trách | Nội dung đã thực hiện | % | Còn thiếu / phụ thuộc |
|---|---|---|---:|---|
| 7.1 | Thành | Đã đọc Related Work hiện có; giữ nguyên phạm vi và citation hiện có | 75% | Cần Thành kiểm tra citation và mô tả thực nghiệm |
| 7.2 | Thành | Đã đọc pipeline và phương thức A/B/C′ | 75% | Cần đối chiếu sơ đồ với thiết lập GPU thực tế |
| 7.3 | Thành | Đã đọc mô tả thiết kế và ngưỡng token | 70% | Cần Thành xác nhận thuật ngữ và mức độ khẳng định |
| 7.4 | Thành | Đã đọc `references.bib` và `REFERENCE_AUDIT.md` | 50% | Cần xác minh metadata, DOI và các entry `and others` |
| 7.5 | Khoa | Hoàn thiện `methodology.tex`: quy trình resize 28-px, `Budget(112,28)`, C′ search, kiểm chứng processor, prompt serialization, +336 text tokens, và xác minh đầy đủ profile GPU BF16 | 100% | Đã xong trên nhánh `paper/khoa-methodology-repro` |
| 7.8 | Tài | Hoàn thiện Introduction, mô tả pilot cố định, RQ và đóng góp | 85% | Khoa đã xác nhận prompt và revision GPU (`cc594898...`) |
| 7.9 | Tài | Hoàn thiện phần experimental design, token matching và experimental profiles | 95% | Khoa đã cập nhật processor/prompt/precision GPU trong `methodology.tex` |
| 7.10 | Tài | Viết Discussion theo CPU/GPU, B--A, B--C′, ceiling, cost và uncertainty | 85% | Đã có raw GPU `by_question.csv` và `paired_comparisons.csv` để Tài bỏ câu "raw GPU unavailable" |
| 7.11 | Tài | Hoàn thiện Limitations và Conclusion; trả lời RQ thận trọng | 85% | Đã có dữ liệu GPU gốc để cập nhật lại Limitations/Future work |
| 7.12 | Tài | Cập nhật Abstract và Keywords | 80% | Cần rà soát độ dài và nhất quán sau compile |
| 8.1 | Khoa | Hoàn thiện mã nguồn (`src/inference/*`), CLI, file cấu hình (`configs/gpu_bf16_pilot40_v1.json`), artifact GPU gốc (`experimental_result_sheets/gpu_bf16_pilot40_v1/`) và hướng dẫn chạy (`README.md`) | 100% | Đã xong trên nhánh `paper/khoa-methodology-repro` |
| 8.3 | Tài/Thành | Tích hợp các section đã viết vào `main.tex`; compile thành công | 75% | Cần rà soát mạch và PDF lần cuối |
| 8.4 | Thành | Đã compile; kiểm tra 5 trang và bố cục cơ bản | 55% | Cần Thành kiểm tra overflow/cross-reference và template |
| 8.5 | Tài | Rà soát lập luận khoa học trong các section của Tài | 70% | Cần review chéo của Thành/Khoa/Kiệt |
| 8.6 | Thành | Đã compile PDF và kiểm tra trực quan cơ bản | 45% | Cần Thành kiểm tra citation, trang và formatting cuối |

## Nội dung đã thực hiện

- Cập nhật Abstract để phản ánh kết quả GPU và CPU đã xác minh.
- Cập nhật Introduction: pilot 40 câu là cố định, 20/20 và 10 cặp mỗi category.
- Cập nhật Methodology: quy tắc subset, profile CPU/GPU, model revision CPU và giới hạn GPU.
- Viết Discussion: overall, B--A, B--C′, Attribute Change, Event Order, pair, cost và hypotheses.
- Viết Limitations/Conclusion: trả lời RQ, phân biệt main/supplementary và giới hạn bằng chứng.
- Tạo `EXPERIMENT_AUDIT.md` để ghi nguồn dữ liệu và mâu thuẫn.
- Chạy `latexmk -pdf main.tex`; kết quả thành công, `paper/main.pdf` 5 trang.
- Kiểm tra trực quan trang 1, trang 3--5; không thấy tràn cột hoặc chồng lấn.
- `git diff --check` không báo lỗi.

## Kết quả compile

- `latexmk -pdf main.tex`: thành công.
- `paper/main.pdf`: 5 trang, được repository theo dõi và đã cập nhật.
- Không có undefined citation/reference hoặc overfull box.
- Có underfull warnings ở `methodology.tex` và `experimental_setup.tex`.
- Các hình revised PNG được tạo bằng `paper/figures/build_revised_figures.py`
  và đã được kiểm tra trực quan.

## Cập nhật đợt chạy đầy đủ TempCompass 1.580 câu (19/12/2026)

- Đã hoàn tất **100% (7.900/7.900 lượt)** trên toàn bộ 1.580 câu TempCompass (5 chiều × 5 cấu hình `A`, `B`, `C_prime`, `T`, `S`) trên NVIDIA A100-SXM4-40GB BF16 với cơ chế checkpoint & resume Google Drive (`experimental_result_sheets/gpu_bf16_tempcompass_full_v1/`, `configs/gpu_bf16_tempcompass_full_v1.json`).
- Xác minh tái lập **120/120 (100% bit-for-bit)** với đợt chạy độc lập `pilot40_v1` trước đó và **1.580/1.580 (100%)** khớp visual token B--C′ trong ngưỡng ≤ 5%.
- Đã cập nhật đồng bộ toàn bộ bản thảo bài báo (`main.tex` abstract, `introduction.tex`, `related_work.tex`, `pipeline.tex`, `methodology.tex`, `experimental_setup.tex`, `results.tex`, `discussion.tex`, `conclusion.tex`) sang kết quả đầy đủ 1.580 câu kèm kiểm định McNemar chính xác, p95 latency, chẩn đoán T/S, 338 cặp đối chứng và đối chiếu 40 câu với CPU NF4 — không còn câu lỗi thời về thiếu dữ liệu GPU gốc và không còn tên hàm/run nội bộ trong bài báo.

## TODO

- [x] Xác nhận revision (`cc594898137f460bfe9f0759e9844b3ce807cfb5`) và processor settings của GPU BF16.
- [x] Xác nhận prompt serialization, decoding và software versions của GPU.
- [x] Đưa raw GPU predictions/resource_usage/smoke/scores cho cả `pilot40_v1` và toàn bộ `tempcompass_full_v1` (1.580 câu × 5 cấu hình) vào `experimental_result_sheets/`.
- [x] Cập nhật đồng bộ toàn bộ `paper/sections/*.tex` và `main.tex` với kết quả 1.580 câu, kiểm định McNemar, T/S và 338 cặp đối chứng.
- [x] Rà soát citation và bibliography; metadata chính thức đã được kiểm tra.
- [x] Tích hợp 4 hình PNG đã chuẩn bị và kiểm tra trực quan.
- [x] Compile PDF 8 trang, không undefined citation/reference.
- [x] Đối chiếu 12 PDF trong `paper_ppnckh` và metadata nguồn công khai.
- [x] Tạo `paper/citation_audit.md` với vị trí section/trang và trạng thái xác minh.
- [x] Tạo verifier số liệu và tài liệu reproducibility.
- [ ] Review chéo toàn bộ nhóm trước khi nộp chính thức.

## Quyết định khoa học chưa chốt

- Chọn GPU BF16/A100 làm main experiment; CPU NF4 quick làm supplementary.
- Không gộp CPU và GPU thành một lần chạy.
- Không khẳng định statistical significance.
- Không suy ra causal effect từ một câu trả lời đúng hoặc 40 câu.
