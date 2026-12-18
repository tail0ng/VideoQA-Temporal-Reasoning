# Tiến độ bản thảo bài báo

Tài liệu này ghi trạng thái thực tế sau lần khảo sát dữ liệu và chỉnh sửa bản thảo.

## Trạng thái chung

- Branch làm việc: `paper/wbs-7-8-tai-thanh-draft`
- Cơ sở: `origin/main` commit `bad3fff`
- Working tree: sạch trước khi chỉnh sửa; chưa commit.
- Dữ liệu thực nghiệm được kiểm tra từ ba nguồn: output local, remote branch GitHub và PDF Sheet.
- Bản thảo hiện dùng GPU BF16/A100 làm bằng chứng chính, CPU NF4 quick làm bằng chứng bổ sung.

## Tiến độ theo WBS

| WBS | Người phụ trách | Nội dung đã thực hiện | % | Còn thiếu / phụ thuộc |
|---|---|---|---:|---|
| 7.1 | Thành | Đã đọc Related Work hiện có; giữ nguyên phạm vi và citation hiện có | 75% | Cần Thành kiểm tra citation và mô tả thực nghiệm |
| 7.2 | Thành | Đã đọc pipeline và phương thức A/B/C′ | 75% | Cần đối chiếu sơ đồ với thiết lập GPU thực tế |
| 7.3 | Thành | Đã đọc mô tả thiết kế và ngưỡng token | 70% | Cần Thành xác nhận thuật ngữ và mức độ khẳng định |
| 7.4 | Thành | Đã đọc `references.bib` và `REFERENCE_AUDIT.md` | 50% | Cần xác minh metadata, DOI và các entry `and others` |
| 7.8 | Tài | Hoàn thiện Introduction, mô tả pilot cố định, RQ và đóng góp | 85% | Cần Khoa/Kiệt xác nhận prompt và revision GPU |
| 7.9 | Tài | Hoàn thiện phần experimental design, token matching và experimental profiles | 80% | Khoa cần xác nhận processor/prompt/precision GPU |
| 7.10 | Tài | Viết Discussion theo CPU/GPU, B--A, B--C′, ceiling, cost và uncertainty | 85% | Cần raw GPU predictions để phân tích theo question_id |
| 7.11 | Tài | Hoàn thiện Limitations và Conclusion; trả lời RQ thận trọng | 85% | Cần xác nhận main/supplementary experiment |
| 7.12 | Tài | Cập nhật Abstract và Keywords | 80% | Cần rà soát độ dài và nhất quán sau compile |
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
- `figures/pipeline.pdf` phát ra cảnh báo xref/PDF damaged; PDF được reconstruct khi compile nhưng file nguồn figure chưa được sửa.

## TODO

- Xác nhận revision và processor settings của GPU BF16.
- Xác nhận prompt serialization, decoding và software versions của GPU.
- Kiểm tra raw GPU predictions nếu có; hiện PDF chỉ có bảng tổng hợp.
- Rà soát citation và bibliography.
- Rà soát lại `figures/pipeline.pdf` nếu Thành quyết định sửa.
- Kiểm tra overflow/cross-reference cuối sau thay đổi của Thành.
- Kiểm tra `git diff --check`, `git status`, `git diff --stat`.

## Quyết định khoa học chưa chốt

- Chọn GPU BF16/A100 làm main experiment; CPU NF4 quick làm supplementary.
- Không gộp CPU và GPU thành một lần chạy.
- Không khẳng định statistical significance.
- Không suy ra causal effect từ một câu trả lời đúng hoặc 40 câu.
