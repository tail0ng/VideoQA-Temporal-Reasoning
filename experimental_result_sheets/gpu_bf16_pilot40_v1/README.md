# TempCompass · Kết quả BF16 trên 40 câu

Lần chạy `main_bf16_pilot40_v1_colab` dùng Qwen2.5-VL-7B-Instruct trên NVIDIA A100-SXM4-40GB, BF16, SDPA, batch size 1 và giải mã greedy tối đa 8 token. Tập `tempcompass-pilot40-v1` gồm 20 câu Attribute Change và 20 câu Event Order, tạo thành 20 cặp đối chứng.

## Độ chính xác

| Cấu hình | Attribute Change | Event Order | Tổng | Cặp đúng cả hai câu |
|---|---:|---:|---:|---:|
| A · 12 ảnh toàn cảnh | 14/20 | 19/20 | 33/40 (82,5%) | 14/20 |
| B · 12 ảnh toàn cảnh và 48 vùng cắt | 15/20 | 19/20 | 34/40 (85%) | 14/20 |
| C′ · 12 ảnh toàn cảnh độ phân giải cao hơn | 15/20 | 19/20 | 34/40 (85%) | 14/20 |

B và C′ cho cùng 40 đáp án, trong đó có 6 câu sai. Cả hai sửa được đúng một lỗi của A ở video 1099116143. Trong video gốc, bọt trắng xuất hiện trên bề mặt chất lỏng màu hồng. A dự đoán bọt biến mất. Ở video đảo chiều, cả ba đều trả lời sai nên số cặp đúng trọn vẹn không tăng.

Trong nhóm Attribute Change, B và C′ đúng 10/10 video gốc và 5/10 video đảo chiều. Ở cả năm cặp có lỗi, mỗi cấu hình này đều chọn cùng nội dung trả lời cho hai chiều dù đáp án đúng thay đổi. A đúng 9/10 video gốc và 5/10 video đảo chiều. Cả ba đúng trọn vẹn 5/10 cặp Attribute Change và 9/10 cặp Event Order.

## Chi phí mỗi lượt

| Cấu hình | Token ảnh | Tiền xử lý (ms) | Suy luận (ms) | Tổng (ms) | VRAM tối đa (MiB) |
|---|---:|---:|---:|---:|---:|
| A | 1.344 | 175,8 | 557,5 | 739,7 | 16.429 |
| B | 2.688 | 344,6 | 1.298,2 | 1.655,0 | 17.041 |
| C′ | 2.640 | 233,1 | 1.163,3 | 1.407,4 | 16.905 |

Các cột thời gian là trung vị của 40 lượt. Tổng thời gian mỗi lượt gồm chuẩn bị ảnh, chuyển dữ liệu, sinh và giải mã câu trả lời. Nạp mô hình và trích khung hình được tính riêng. VRAM là đỉnh phân bổ của PyTorch, gồm trọng số.

Toàn bộ 40 câu đạt ngưỡng ghép token ảnh 5%, với độ lệch 48/2.688 = 1,79%. B có thêm 336 token ngoài phần ảnh trên mỗi câu so với C′. Thời gian tổng trung vị của B cao hơn C′ 17,6% và gấp 2,24 lần A. So sánh này chỉ ghép theo token ảnh. Không thể quy toàn bộ chênh lệch thời gian cho thao tác cắt ảnh.

Trên tập này, chưa quan sát thấy lợi thế về độ chính xác của B so với C′. Chênh lệch so với A chỉ đến từ một câu. Mẫu gồm các cặp liên quan và một số nhóm dùng chung video nguồn, nên chưa đủ cơ sở khái quát sang toàn bộ TempCompass.

## Kiểm tra dữ liệu

- Đã đối chiếu mã băm của bộ câu hỏi, thứ tự lựa chọn, đáp án và mã cặp với dữ liệu tham chiếu. Các ID và đáp án khớp bảng của Kiệt tại commit 4464c2a.
- Có 120 tổ hợp câu hỏi và cấu hình duy nhất. Các tệp CSV khớp nhật ký JSONL. Toàn bộ đáp án hợp lệ, không có lỗi hoặc lượt thiếu. Số ảnh, kích thước và số token khớp lần kiểm tra trên CPU.
- Dùng src/evaluation/evaluate.py tại commit 4464c2a để chấm riêng ba CSV theo question_id. Các tệp scores_*.json chứa kết quả chấm. Bảng by_question.csv chứa từng câu. Bảng paired_comparisons.csv so sánh hai cấu hình trên cùng câu. Cột both_correct trong summary.csv đếm các cặp video mà một cấu hình trả lời đúng cả hai câu.
- Câu trả lời tự do trong smoke.json dừng giữa câu với giới hạn 8 token. Đây là lượt kiểm tra một ảnh, nằm ngoài 120 câu trả lời trắc nghiệm.
