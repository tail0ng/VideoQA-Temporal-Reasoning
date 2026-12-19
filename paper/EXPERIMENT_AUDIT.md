# Đối chiếu dữ liệu thực nghiệm

Tài liệu này ghi các nguồn dữ liệu đã kiểm tra và mức độ xác minh. Không ghi đường dẫn máy cá nhân.

## 1. Git và workspace

- Branch ban đầu khi bắt đầu: `paper/wbs-5.1-5.3-writing-infra`.
- Working tree ban đầu: sạch.
- Sau `git fetch --all --prune`, `main` local bị lệch 16 commit so với `origin/main`.
- Đã fast-forward `main` và tạo branch `paper/wbs-7-8-tai-thanh-draft` từ `origin/main`.
- Commit cơ sở hiện tại: `bad3fff` (`origin/main`).
- Commit GitHub có dữ liệu CPU: `7674e9321613e5fcb6f4e34284c53922f15d5e3a` trên `origin/feat/tempcompass-data-loader`.
- Commit paired evaluation: `4be598472f7d73e07a84e580ecc9055e611ad72b`.
- Commit inference notebook: `40eea3921aab104843858bfaaad9d0828b13f521` trên `origin/feature/khoa-inference`.

## 2. Dữ liệu local

Đã kiểm tra `outputs/`, `results/`, `data/`, `notebooks/` và các thư mục ignored.

- `outputs/tempcompass/1059718130/manifest.json`: 12 frame, 48 crop, 12 frame cấu hình A, 60 input cấu hình B.
- Có 12 PNG frame và 48 PNG crop.
- `data/tempcompass/1059718130.mp4`: video local 835,175 byte.
- `results/` chỉ có `.gitkeep`.
- `notebooks/` chỉ có `.gitkeep`.
- Local output là preprocessing/validation, không chứa prediction hoặc evaluation.
- Không có output GPU gốc trong workspace local.

## 3. GitHub remote

### Dữ liệu CPU đã xác minh

`origin/feat/tempcompass-data-loader` chứa:

- `experimental_result_sheets/pilot40_accuracy.csv`
- `experimental_result_sheets/pilot40_predictions.csv`
- `experimental_result_sheets/pilot40_resource_usage.csv`
- `experimental_result_sheets/pilot40_results.csv`
- `experimental_result_sheets/pilot40_samples.csv`
- `experimental_result_sheets/pilot40_paired_summary.csv`
- `experimental_result_sheets/resource_measurements/cpu_quick_20261215T143142855277Z/`

Run ID CPU: `cpu_quick_20261215T143142855277Z`.

- Device: CPU, 8 threads.
- Precision: NF4 double quantization; nonquantized weights BF16; compute FP32.
- Profile: `quick_cpu_letterbox4_v1`.
- Model revision: `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
- 40/40 câu hợp lệ.
- Visual tokens: A 48, B 240, C′ 240.
- Token matching: 40/40 B--C′ pairs, relative error 0.
- Accuracy: A 77.5%, B 77.5%, C′ 90.0%.
- Attribute Change: A/B 55%, C′ 80%.
- Event Order: A/B/C′ 100%.

### Dữ liệu GPU BF16 toàn bộ TempCompass 1.580 câu đã xác minh (`full_bf16_tempcompass_full_v1`)

Đợt thực nghiệm quy mô đầy đủ trên toàn bộ **1.580 câu hỏi / 410 video / 5 chiều TempCompass** với đủ **5 cấu hình (`A`, `B`, `C_prime`, `T`, `S` = 7.900 lượt suy luận)** đã hoàn tất 100% và được lưu trữ bản gọn xác minh trong `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/` (file cấu hình: `configs/gpu_bf16_tempcompass_full_v1.json`):

- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/run_config.json` (2 phiên Colab nối tiếp qua checkpoint Google Drive)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/smoke.json` (`load_seconds=54.62 s`, `loaded_vram_mib=15816.1 MiB`, `inference_ms=195.95 ms`)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/checkpoint_status.json` (`7900/7900`, `100.0% complete`)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/predictions.csv` (7.900 dòng)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/run/resource_usage.csv` (7.900 dòng)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/by_question.csv` (1.580 dòng)
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/summary.csv`
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/paired_comparisons.csv`
- `experimental_result_sheets/gpu_bf16_tempcompass_full_v1/contrast_pairs_summary.csv` (338 cặp đối chứng trên toàn bộ TempCompass)

Thông số xác minh chính:
- **Tính hoàn chỉnh & hợp lệ:** `1580/1580` `ok` ở `A`, `B`, `C_prime`, `S` (`0` OOM, `0` lỗi); `1579/1580` `ok` + `1` `invalid_answer` ở `T` (`1024867412_1034049020_0:order:2`, do file gốc TempCompass thiếu ký tự xuống dòng trước đáp án đầu tiên nên chỉ còn 2 lựa chọn A/B và `T` trả về `C`, được chấm sai).
- **Khớp ngân sách visual token B--C′:** **1.580/1.580 (100,0%) đạt ngưỡng ≤ 5%**, không phóng to vượt pixel gốc:
  - 1.361 câu khung ngang: `A = 392x224` (`1344`), `B = 392x224 + 4×196x112` (`2688`), `C′ = 560x308` (`2640`, lệch `1.79%`).
  - 219 câu khung đứng/vuông: `A = 280x308` (`1320`), `B = 280x308 + 4×140x140` (`2520`), `C′ = 392x420` (`2520`, lệch `0.00%` tuyệt đối).
- **Khả năng tái lập 100% đối chiếu `pilot40_v1`:** Trên đúng 40 câu thuộc `pilot40_v1`, kết quả dự đoán trùng khớp **120/120 (100% bit-for-bit)** với đợt chạy độc lập `main_bf16_pilot40_v1_colab` (`A=82.5%`, `B=85.0%`, `C′=85.0%`), đồng thời bổ sung `T=40.0%` (`3/20` cặp) và `S=32.5%` (`0/20` cặp).
- **Kết quả chính & kiểm định McNemar hai phía chính xác (`n=1580`):**
  - Accuracy tổng: `T = 44.87%`, `S = 55.89%`, `A = 71.39%`, `B = 69.87%`, `C′ = 71.96%`.
  - `B − C′ = −2.09 pp` (`p = 0.0057`, có ý nghĩa thống kê α = 0.01; riêng `Speed`: `−5.99 pp`, `p = 0.0054`).
  - `B − A = −1.52 pp` (`p = 0.0293`, có ý nghĩa thống kê α = 0.05) với độ trễ tăng `2.33×` median (`1298.2` vs `556.6 ms`) và `2.50×` p95 (`1449.5` vs `580.2 ms`).
  - `C′ − A = +0.57 pp` (`p = 0.3742`, không có ý nghĩa thống kê) với độ trễ `2.09×` (`1162.5` vs `556.6 ms`).
  - `B` thua `C′` trên cả độ chính xác lẫn tài nguyên (`1298.2` vs `1162.5 ms` median; `1449.5` vs `1177.6 ms` p95; `17048.7` vs `16909.7 MiB` VRAM).
  - Cặp đối chứng (338 cặp): `Attribute Change` (`141` cặp) `C′ = 65.25%` > `A = 63.83%` > `B = 60.99%`; `Event Order` (`56` cặp tuần tự) `C′ = 92.86%` > `A = B = 91.07%`; `Direction` (`141` cặp) `A = B = 16.31%`, `C′ = 14.89%`.

### Dữ liệu GPU 40 câu pilot đã xác minh (`main_bf16_pilot40_v1_colab`)

Toàn bộ mã nguồn suy luận GPU (`src/inference/engine.py`, `inputs.py`, `run.py`, `runtime.py`, `token_budget.py`, `notebooks/khoa_inference.ipynb`, `notebooks/pack.py`, `tests/test_inference.py`), file cấu hình (`configs/gpu_bf16_pilot40_v1.json`) và bộ artifact đầu ra gốc đã được đưa vào nhánh `paper/khoa-methodology-repro`:

- `experimental_result_sheets/gpu_bf16_pilot40_v1/run/run_config.json`
- `experimental_result_sheets/gpu_bf16_pilot40_v1/run/smoke.json`
- `experimental_result_sheets/gpu_bf16_pilot40_v1/run/predictions.csv` (120 dòng)
- `experimental_result_sheets/gpu_bf16_pilot40_v1/run/resource_usage.csv` (120 dòng)
- `experimental_result_sheets/gpu_bf16_pilot40_v1/by_question.csv`
- `experimental_result_sheets/gpu_bf16_pilot40_v1/paired_comparisons.csv`
- `experimental_result_sheets/gpu_bf16_pilot40_v1/summary.csv`
- `experimental_result_sheets/gpu_bf16_pilot40_v1/scores_A.json`, `scores_B.json`, `scores_C_prime.json`

Run ID GPU: `main_bf16_pilot40_v1_colab`.

- Model & revision: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` (trùng khớp tuyệt đối với đợt CPU).
- Phần cứng & stack: NVIDIA A100-SXM4-40GB (`40441.375 MiB` VRAM, driver `580.82.07`), `torch.bfloat16`, `sdpa`, `batch_size=1`, greedy (`do_sample=False`, `max_new_tokens=8`, `num_beams=1`), PyTorch `2.14.1+cu130`, CUDA `13.0`, Transformers `4.52.4`, Python `3.13.18`.
- Warm-up & smoke test (`smoke.json`): `warmup_status=ok`, lượt đo 1 ảnh `392x224` (`112` visual tokens) đạt `338.7 ms` inference và `15882.6 MiB` peak VRAM.
- Ngân sách & kích thước ảnh thực đo: `Budget(full=112, crop=28)`, không letterbox (`use_fast=False`, `do_resize=False`, `truncation=False`):
  - A: 12 ảnh `392x224` (`1344` visual tokens; median text tokens `252`).
  - B: 12 ảnh `392x224` + 48 crop `196x112` (`2688` visual tokens; median text tokens `588`, tăng `+336` token ngoài ảnh do nhãn vị trí và thẻ ảnh).
  - C′: 12 ảnh `560x308` (`2640` visual tokens; median text tokens `252`). Không có video nào bị upscale vượt độ phân giải nguồn (`596x336`–`608x336`).
- Kiểm tra ghép token B--C′: **40/40 câu đạt ngưỡng ≤ 5%** (`token_match=True`, sai lệch cố định `48/2688 = 1.79%`).
- Kiểm tra tính hợp lệ & đối chiếu question ID: **120/120 lượt `status=ok`**, 0 OOM, 0 đáp án không hợp lệ; mã băm `samples_sha256` (`eb915f87d3f7b55ec9e16397a7ade4916f73daad99ff148ccfe63671010fe474`) khớp bit-for-bit với 40 câu trong `tempcompass-pilot40-v1`; cả 3 cấu hình đã được chấm bằng `src/evaluation/evaluate.py`.
- Phân tích từng câu & từng cặp đối chứng (`by_question.csv`, `paired_comparisons.csv`):
  - B và C′ cho ra **cùng đáp án trên cả 40/40 câu** (`different_predictions = 0`).
  - B và C′ sửa được đúng **1 câu** của A: `1099116143:attribute_change:0` (video gốc, bọt trắng xuất hiện trên chất lỏng hồng); bản đảo chiều `1099116143_reverse` cả 3 cấu hình đều sai nên số cặp đúng cả hai câu giữ nguyên đúng cùng **14/20 cặp** (5/10 Attribute Change, 9/10 Event Order).
  - Trong Attribute Change, B và C′ đúng **10/10 video gốc** nhưng chỉ đúng **5/10 video đảo chiều** (cả 5 cặp sai đều lặp lại đáp án của video gốc bất chấp phát ngược).
  - Lưu ý mật độ điểm ảnh: với `full=112` (`392x224`) và `crop=28` (`196x112`), mỗi vùng cắt trong B có mật độ điểm ảnh ngang đúng 1 góc phần tư của A, trong khi C′ (`560x308`) có mật độ điểm ảnh cao hơn cả hai.
  - Phân vị p95 `inference_ms`: A = `567.9 ms`, B = `1309.9 ms`, C′ = `1179.2 ms`.

> **Ghi chú bàn giao cho Kiệt và Tài:** Các đoạn trước đây ghi *"raw GPU predictions/revision unavailable"* trong `experimental_setup.tex`, `results.tex`, `discussion.tex` và `conclusion.tex` hiện đã có đầy đủ bằng chứng xác minh trong `experimental_result_sheets/gpu_bf16_pilot40_v1/` để cập nhật đồng bộ.

## 4. PDF Sheet kết quả thực nghiệm

PDF có 2 trang. Trang 1 chứa preprocessing validation, sample sheet và CPU resource usage/predictions. Trang 2 chứa CPU accuracy và bảng tổng hợp BF16/A100 40GB.

### GPU BF16/A100 40GB

| Category | Config | N | Correct | Accuracy | Pairs | Both-correct | Median visual tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| All | A | 40 | 33 | 82.5% | 20 | 14 | 1344 |
| All | B | 40 | 34 | 85.0% | 20 | 14 | 2688 |
| All | C′ | 40 | 34 | 85.0% | 20 | 14 | 2640 |
| Attribute Change | A | 20 | 14 | 70% | 10 | 5 | 1344 |
| Attribute Change | B | 20 | 15 | 75% | 10 | 5 | 2688 |
| Attribute Change | C′ | 20 | 15 | 75% | 10 | 5 | 2640 |
| Event Order | A | 20 | 19 | 95% | 10 | 9 | 1344 |
| Event Order | B | 20 | 19 | 95% | 10 | 9 | 2688 |
| Event Order | C′ | 20 | 19 | 95% | 10 | 9 | 2640 |

- B--A overall: +2.5 percentage points.
- B--C′ overall: 0 percentage points.
- Median B/C′ token difference: 48 tokens, 1.8% relative to B.
- PDF chỉ là bảng tổng hợp; không có raw GPU predictions hoặc per-question resource records.

## 5. Đối chiếu và mâu thuẫn

- CPU và GPU có cùng 40 question IDs nhưng không phải cùng run/profile.
- Không lấy latency CPU để mô tả GPU.
- Không gộp accuracy CPU và GPU.
- CPU B--A = 0; GPU B--A = +2.5 percentage points.
- CPU C′--B = +12.5 percentage points; GPU C′--B = 0.
- CPU A/B predictions khác nhau ở 5 câu nhưng accuracy không đổi.
- CPU C′ thay đổi 5 prediction so với B, toàn bộ 5 thay đổi đều thành đúng.
- GPU raw predictions không có nên không thể phân tích question_id.
- PDF GPU không xác nhận model revision, processor settings hoặc token matching rate từng cặp.

## 6. Kết luận về lựa chọn thực nghiệm

- Chọn đợt **GPU BF16/A100 40GB toàn bộ TempCompass (1.580 câu × 5 cấu hình A/B/C′/T/S = 7.900 lượt)** làm bằng chứng thực nghiệm chính (`experimental_result_sheets/gpu_bf16_tempcompass_full_v1/`).
- Giữ đợt 40 câu đối chứng (GPU BF16 khớp 120/120 bit-for-bit và CPU NF4 quick bổ sung) để kiểm chứng tính tái lập và đối chiếu liên hồ sơ, không gộp CPU và GPU vào chung bảng tổng hợp.
- Đã có đầy đủ kiểm định thống kê McNemar hai phía chính xác (`n=1.580`), tỷ lệ khớp token từng câu (100% trong ngưỡng ≤ 5%), độ trễ trung vị & p95, peak VRAM, chẩn đoán T/S và phân tích 338 cặp đối chứng; mọi section của `paper/` đã được cập nhật đồng bộ.
