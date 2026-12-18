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

### Dữ liệu GPU trên GitHub

- `origin/feature/khoa-inference` có notebook inference nhưng không có raw result GPU.
- `origin/feat/tempcompass-data-loader` không có file GPU/A100/BF16 raw.
- Không tìm thấy `summary.json` GPU, `predictions` GPU, `resource_usage` GPU hoặc `native_profile_results` GPU.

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

- Chọn GPU BF16/A100 40GB làm main experiment vì phù hợp thiết kế proposal và là profile có thông số BF16/A100.
- Chọn CPU NF4 quick làm supplementary experiment để kiểm tra input construction và prediction-level behavior.
- Không gọi CPU quick là main experiment.
- Không khẳng định statistical significance hoặc causal effect.
- Các thông tin còn thiếu phải được Khoa/Kiệt xác nhận trước khi nộp chính thức.
