# Bảng kết quả thực nghiệm pilot40

Đã hoàn tất và kiểm chứng run `cpu_quick_20261215T143142855277Z`: 40 câu hỏi
× A/B/C′ = **120 kết quả thực đo**, gồm 30 nhóm inference, mỗi nhóm 4 câu.
Tất cả Predictions/Resource Usage và 9 dòng Accuracy đã hoàn thành, không có
đầu ra thiếu hoặc không hợp lệ. Cache tensor, output token IDs, log thời gian,
đáp án chuẩn và hash cả 5 shard weights chính thức đều đã được kiểm tra.

| Cấu hình | Đúng/tổng | Accuracy | Visual token/câu | Trung vị thời gian cả nhóm 4 câu (s) |
| --- | --- | --- | --- | --- |
| A | 31/40 | 77.5% | 48 | 100.588447 |
| B | 31/40 | 77.5% | 240 | 182.273959 |
| C′ | 36/40 | 90.0% | 240 | 153.476437 |

Xem [báo cáo kiểm chứng đầy đủ](resource_measurements/cpu_quick_20261215T143142855277Z/validation.json)
và [tóm tắt kết quả](resource_measurements/cpu_quick_20261215T143142855277Z/summary.json).
Bản chụp 4 CSV cuối được lưu trong
`resource_measurements/cpu_quick_20261215T143142855277Z/results_snapshot/`.
Các kiểm tra preprocessing và tính tương đương quantization đã qua: 7 tests.

**CSV hiện tại dùng cấu hình nhanh do người dùng cho phép:**
`profile=quick_cpu_letterbox4_v1`. Vẫn đủ 40 câu hỏi và A/B/C′, 12 thời điểm
midpoint như trước. A/B letterbox ảnh/crop thành 56×56, C′ letterbox ảnh toàn
khung thành 140×112, giữ tỉ lệ nội dung và thêm viền đen. Processor thực tế đã
đo A=48, B=240, C′=240 visual token/câu; C′ khớp B chính xác. Đây là cấu hình
ảnh nhỏ, không phải kết quả của ngân sách ảnh gốc.

Profile nhanh đo chuẩn bị đầu vào một lượt/câu, dùng nhãn thời gian/vùng ảnh
rút gọn và greedy **1 output token**. Model xử lý đồng thời 4 câu. Các cột
`inference_time_s`, `batch_inference_time_s` và RAM inference ghi số đo chung
của cả nhóm, lặp lại trên bốn dòng thành viên: đó là thời gian hoàn tất đồng
thời của từng yêu cầu, **không cộng bốn dòng thành chi phí chạy nối tiếp**.
`batch_throughput_qps = batch_size / batch_inference_time_s`; không dùng phép
chia này để giả làm latency nối tiếp. `batch_id`, `batch_size`, `latency_scope`
và `profile` cho biết rõ điều kiện đo.

Trong profile nhanh, `processor_time_s` gồm đọc ảnh, letterbox, image processor
và tokenization prompt; RAM mỗi giai đoạn được lấy mẫu 25 ms, bao gồm bộ nhớ
tiến trình đang có. Inference chỉ tính `model.generate`, chưa bao gồm nạp
weights hay đọc cache đầu vào. Predictions dùng đầu ra nguyên văn; Accuracy
chấm mọi câu trong nhóm, kể cả đầu ra không hợp lệ (tính sai). GPU VRAM không
áp dụng cho CPU và giữ trống.

Kết quả ngân sách gốc đã hoàn thành trước khi đổi profile được giữ tại
`resource_measurements/cpu_inference_20261215T141256622059Z/native_profile_results/`.
Các bảng `cpu_inputs_...` bên dưới mô tả phép đo ngân sách gốc đã lưu lịch sử;
`src/inference/run_quick_cpu.py` và log `cpu_quick_...` ghi cấu hình nhanh hiện tại.

Mỗi CSV có thể nhập vào một sheet trong Excel hoặc Google Sheets.
Các file dùng UTF-8, dấu phẩy và một dòng tiêu đề.

| Phần | File | Số dòng dữ liệu |
| --- | --- | --- |
| Samples | `pilot40_samples.csv` | 40 |
| Predictions | `pilot40_predictions.csv` | 120 |
| Accuracy | `pilot40_accuracy.csv` | 9 |
| Resource Usage | `pilot40_resource_usage.csv` | 120 |
| Kết quả từng lượt | [pilot40_results.csv](pilot40_results.csv) | 120 |
| So sánh cùng tập câu hỏi | [pilot40_paired_summary.csv](pilot40_paired_summary.csv) | 3 |

Samples giữ nguyên 40 câu hỏi đã chọn: 20 Attribute Change và 20 Event Order.
Predictions chứa đầu ra model của những lượt đã hoàn thành; những lượt chưa
chạy vẫn để trống. Accuracy chỉ tổng hợp khi đã đủ câu hỏi của nhóm tương ứng.
Resource Usage được điền bằng các phép đo CPU thực tế; xem phạm vi đo bên dưới.
Ô trống nghĩa là chưa đo/không áp dụng, không phải bằng 0. `reference_samples`
được điền từ Samples, không phải số câu đã inference thành công.

Các cấu hình theo thiết kế trong `paper/sections/methodology.tex`:

- `A`: 12 ảnh toàn khung tại 12 thời điểm.
- `B`: 12 ảnh toàn khung và 48 crop, tổng cộng 60 ảnh.
- `C_prime` (C′): 12 ảnh toàn khung có độ phân giải cao hơn, khớp ngân sách
  visual token với B. CLI preprocessing xuất A/B; script đo tài nguyên tạo thêm
  C′ trong RAM và kiểm tra số token qua processor thực tế.

## So sánh A/B/C′ trên cùng tập câu hỏi

Từ thư mục gốc, chạy `.venv/bin/python -m src.evaluation.paired` để tạo lại
hai CSV cuối từ Samples, Predictions và Resource Usage. Có thể dùng
`--root PATH` để chọn thư mục chứa ba CSV nguồn của một lần chạy.

Script ghép theo `question_id` và `configuration` trong cùng `run_id` và
`profile`. Mỗi câu có ba dòng chi tiết. Cột `status` ghi trạng thái prediction,
`resource_status` ghi trạng thái đo tài nguyên. Câu được tính vào `valid_samples`
khi cả ba cấu hình đều hoàn tất ở cả hai bảng và số token B, C′ dương,
có độ lệch tương đối không quá 5%. Các câu bị loại vẫn có `eligible=false`
và `exclusion_reason`. Đáp án đã sinh nhưng sai định dạng vẫn tính sai theo
`is_correct` của evaluator.

Cả ba Accuracy và hai chênh lệch dùng chung các ID đủ điều kiện trong từng
nhóm. Accuracy và `token_match_rate` là tỷ lệ từ 0 đến 1. Hai cột `delta_*_pp`
biểu thị điểm phần trăm. Mức ghép token được tính trên tất cả cặp B–C′ đo được
trước khi loại câu, kể cả cặp vượt ngưỡng. Tỷ lệ có mẫu số bằng 0 để trống.

## Samples và Predictions

Samples chứa ID câu hỏi/video, nhóm câu hỏi, đáp án chuẩn và đường dẫn video
tính từ thư mục gốc repository. Câu hỏi và lựa chọn đầy đủ nằm trong
`data/tempcompass/subsets/pilot40_v1/questions.jsonl`.

Predictions có một dòng cho mỗi `(run_id, configuration, question_id)`.
Điền cùng `run_id` cho các file của một lần thực nghiệm; khi chạy lại, dùng ID
mới. Ghi đầu ra nguyên văn vào `prediction`; lấy `prediction_label`, `is_valid`,
`is_correct` và `error` từ `src.evaluation.evaluate`. Boolean dùng `true`/`false`.
Dùng `status` là `pending`, `completed` hoặc `failed`; ghi lý do lỗi vào `error`.
`completed` biểu thị đã chạy xong, kể cả khi câu trả lời không hợp lệ.

CLI `src.evaluation.evaluate` yêu cầu `question_id` duy nhất trong một file.
Trước khi gọi CLI này, lọc Predictions theo một `run_id` và một `configuration`, rồi xuất
`question_id,prediction` thành CSV riêng. Không truyền trực tiếp file 120 dòng
vào evaluator. Đối chiếu kết quả theo ID, không theo thứ tự dòng.

## Accuracy

Mỗi cấu hình có ba dòng: Overall, Attribute Change và Event Order.
`reference_samples` là số mẫu tham chiếu (40/20/20); các cột còn lại chỉ điền
sau đánh giá. `total`, `correct`, `incorrect`, `valid`, `invalid`, `missing`
và `accuracy` theo báo cáo evaluator. `accuracy = correct / total`, trong [0, 1].
Câu trả lời thiếu hoặc không hợp lệ tính là sai; `missing` nằm trong `invalid`.
Không tính các dòng `pending` thành kết quả trước khi kết thúc lần chạy.

Với tập đánh giá đầy đủ, `total = reference_samples`. Nếu dùng tập con đủ điều
kiện hoặc tập B/C′ khớp token, ghi rõ các ID bị loại và lý do trong `notes`,
dùng cùng tập ID cho hai cấu hình được so sánh, rồi cập nhật `total` theo tập đó.
Chỉ chuyển `status` sang `completed` sau khi tổng hợp đủ kết quả của tập đánh giá.

## Resource Usage

Lịch sử ngân sách gốc — run CPU đã đo ngày 2026-12-15:
`cpu_inputs_20261215T133300978543Z`, gồm 40 video × 3 cấu hình × 3 lượt =
360 lượt thành công. 120 dòng CSV đã được đối chiếu với log gốc, hash video,
snapshot mã nguồn và grid processor. Tất cả 40 C′ khớp B; độ lệch lớn nhất 4,15%.
Xem [kết quả kiểm chứng](resource_measurements/cpu_inputs_20261215T133300978543Z/validation.json).

| Cấu hình | Trung vị preprocessing (s) | Trung vị processor (s) | Khoảng visual token |
| --- | --- | --- | --- |
| A | 0.259262 | 0.137741 | 2772–3168 |
| B | 0.314531 | 0.262372 | 5940–6336 |
| C′ | 0.255943 | 0.327020 | 5952–6324 |

Các trung vị trên được tổng hợp từ 40 giá trị trung vị theo video/cấu hình.
C′ resize trong phần processor. Run `cpu_inputs_20261215T133300978543Z` chỉ
đo chuẩn bị ảnh, không chạy model; trạng thái của run lịch sử này là `partial`.
Các kết quả generation hiện tại được ghi ở run `cpu_quick_...` riêng. Môi
trường không có CUDA nên GPU VRAM không áp dụng cho các phép đo CPU.

Khóa của mỗi dòng là `(run_id, configuration, question_id)`. Chỉ ghép với
Predictions nếu hai file thực sự thuộc cùng run. Với profile nhanh
`quick_cpu_letterbox4_v1`, chuẩn bị ảnh và generation thuộc cùng `run_id`;
với các run lịch sử, số đo chuẩn bị ảnh và inference có thể có ID riêng.

- `visual_tokens`: số visual token từ đầu vào processor, không suy từ số ảnh.
- `preprocessing_time_s`, `inference_time_s`: thời gian tính bằng giây; ghi rõ
  phạm vi đo và chính sách cache trong `notes` để có thể so sánh giữa cấu hình.
- `preprocessing_scope`: `A_decode_png` đo đọc video, lấy 12 frame, ghi PNG và
  manifest; `B_decode_png_crops` đo thêm 48 crop và ghi PNG tương ứng. A và B
  được chạy độc lập. C′ dùng 12 PNG toàn khung làm nguồn, resize trong RAM.
- `processor_time_s`: thời gian đọc PNG thành RGB PIL và chạy image processor
  Qwen; ở C′ bao gồm tìm kích thước và resize BICUBIC. Không cộng cột
  `token_matching_time_s` lần nữa vì nó đã nằm trong `processor_time_s`.
- `preprocessing_cpu_time_s`: CPU user + system time của riêng preprocessing,
  khác với wall time khi có nhiều luồng xử lý.
- `peak_cpu_rss_mib`: RAM đỉnh của tiến trình chuẩn bị ảnh, bao gồm Python,
  torch/transformers và tensor processor, lấy từ Linux `ru_maxrss`; không phải
  VRAM. Mỗi video/cấu hình chạy trong tiến trình riêng và lặp ba lượt.
- `preprocessing_trials`: số lượt đo thành công; thời gian là trung vị, RAM là
  đỉnh lớn nhất qua các lượt. Hệ điều hành có thể cache video; không xóa OS cache.
- `input_images`, `output_image_bytes`: số ảnh đưa vào processor và tổng byte
  PNG nguồn trên đĩa; ở C′, ảnh độ phân giải cao được tạo trong RAM, không ghi PNG.
- `processor_tensor_bytes`, `processor_dtype`: tổng byte tensor numpy trả về
  bởi processor và dtype của `pixel_values`. Đây không phải precision của model.
- `peak_vram_mib`: bộ nhớ GPU đỉnh tính bằng MiB (1 MiB = 2^20 byte); ghi rõ
  cách đo, ví dụ allocated hay reserved, và đặt lại bộ đếm đỉnh trước lần đo.
- `gpu_name`, `precision`: thiết bị và kiểu số/quantization thực tế.
- `token_match_relative_error`: chỉ điền ở C′, bằng
  `abs(tokens_C_prime - tokens_B) / tokens_B` cho cùng câu hỏi/lần chạy.
  `token_match_pass` là `true` khi tỷ lệ này không quá 0.05, `false` khi vượt
  ngưỡng; để trống khi chưa đo hoặc không áp dụng.
- `status`: `partial` khi đã đo chuẩn bị đầu vào nhưng chưa chạy model;
  `completed` chỉ dùng khi đã có đủ số đo thuộc phạm vi thực nghiệm;
  `failed` khi phép đo thất bại. Lý do thiếu số đo ghi trong `notes`.

Cấu hình processor chính thức được lưu ở `configs/qwen2_5_vl_7b_processor/`,
kèm revision và URL nguồn trong `source.json`. Script không tải model weights.
Tái chạy từ thư mục gốc repository:

```bash
.venv/bin/python -m src.evaluation.measure_resources --repeats 3
```

Mỗi lần chạy lưu `metadata.json`, `trials.jsonl` và bản chụp mã nguồn/cấu hình
trong `resource_measurements/<run_id>/`. Log ghi grid thực tế của từng ảnh,
hash SHA-256 video và nguồn, phiên bản thư viện, phạm vi đo và hash CSV cuối.
Run tiền xử lý dùng chung A/B ban đầu được giữ riêng với tiền tố `preprocess_`;
run đo độc lập A/B/C′ dùng tiền tố `cpu_inputs_`.

Giữ lại các dòng lỗi hoặc không khớp token để truy vết; không tự điền số 0
cho số đo chưa có.

Kiểm chứng kết quả cấu hình nhanh sau khi tiến trình hoàn tất:

```bash
HF_HUB_OFFLINE=1 .cache/cpu-inference-env/bin/python -m src.evaluation.verify_measured_results --verify-cache
```

Lệnh đối chiếu toàn bộ Samples, 120 Resource Usage/Predictions và 9 Accuracy
với log đầu vào, log từng batch, cache tensor, output token IDs và đáp án chuẩn.
Lệnh thất bại nếu run chưa đủ kết quả; chỉ khi kiểm tra đầy đủ mới ghi
`resource_measurements/<run_id>/validation.json` với `complete=true`.
`--allow-incomplete` chỉ phục vụ kiểm tra phần đã chạy và trả báo cáo ghi rõ
`complete=false`; không coi các câu chưa chạy là số đo.

## Đo inference trên CPU

Lần nạp NF4 ban đầu đã dừng do RAM khả dụng dưới 1024 MiB; số đo tại thời
điểm dừng nằm trong `cpu_inference_20261215T140901784592Z/memory_guard.json`.
Không có generation nào hoàn tất trong lần đó. Để giảm mảng tạm khi quantize,
`src/inference/cpu_quantization.py` gọi chính kernel mặc định bitsandbytes trên
các đoạn tối đa 262144 phần tử, luôn căn theo block. Double quantization toàn
cục vẫn do thư viện thực hiện. Test `tests/test_cpu_quantization.py` so sánh
byte weights, scales và nested quantization state với kernel gốc trên FP32,
BF16, FP16, cả tensor không contiguous và block toàn số 0; đã chạy thành công
trong môi trường CPU tùy chọn. Cách này giữ nguyên model, NF4 và block size.

Toàn bộ 120 đầu vào đã được tạo bằng processor/tokenizer thực tế và kiểm tra
số token ảnh trong prompt khớp grid và CSV. Log, hash prompt và hash token IDs
nằm tại `resource_measurements/cpu_full_inputs_20261215T135420677823Z/`.
Đây là kiểm tra đầu vào, chưa phải số đo generation. Khi nạp model, script còn
đọc quantization state của các lớp đã nạp và ghi precision quan sát được vào
metadata/CSV; không dùng cấu hình yêu cầu làm bằng chứng cho precision thực tế.

`src/inference/run_cpu.py` chạy đúng Qwen2.5-VL-7B-Instruct với weights chính
thức ở revision trong `configs/qwen2_5_vl_7b_processor/source.json`.
Môi trường tùy chọn `.cache/cpu-inference-env` dùng transformers 4.57.6,
bitsandbytes 0.48.2, tokenizers 0.22.2 và PyTorch 2.7.1 từ `.venv`; không thay
đổi bộ thư viện preprocessing đã đo trước đó. Quantization là NF4 double quant,
weights không quantize dùng BF16, phép tính của lớp 4-bit dùng FP32.

Sau khi đã tải đủ weights chính thức vào `models/qwen2_5_vl_7b/`:

```bash
HF_HUB_OFFLINE=1 .cache/cpu-inference-env/bin/python -m src.inference.run_cpu --threads 8
```

Script chỉ điền `inference_time_s` sau khi `model.generate` thực sự trả kết quả.
Thời gian không gồm tải weights, preprocessing, processor hay giải mã đáp án.
Mỗi câu chạy một lượt greedy, `max_new_tokens=8`; không warmup nên câu đầu
bao gồm lazy initialization. Đáp án nguyên văn và điểm chấm được lưu ngay vào
Predictions; Accuracy chỉ tổng hợp khi đủ các câu của nhóm tương ứng.

`inference_peak_cpu_rss_mib` là RAM tiến trình được lấy mẫu mỗi 25 ms trong
generation, bao gồm model và đầu vào. `inference_device=cpu`, `inference_threads`
và `inference_trials` ghi rõ điều kiện chạy. GPU VRAM giữ trống vì không áp dụng.
`precision` là precision model thực tế; `processor_dtype` vẫn là dtype đầu vào.

Resource Usage giữ `run_id` của phép đo chuẩn bị ảnh. `inference_run_id` nhận
ID riêng của lần chạy model và ghép với `run_id` của Predictions theo cấu hình
và question ID. Log nằm trong `resource_measurements/cpu_inference_*/`, gồm
console, metadata, prompt, output token IDs, thời gian và đáp án từng câu.
Các dòng có kết quả inference được bỏ qua khi chạy tiếp. Để đối chiếu lần đo
chuẩn bị ảnh cũ, mỗi run inference chụp lại CSV nguồn trước khi cập nhật.

Tiến trình cha kiểm tra RAM khả dụng mỗi 250 ms và dừng tiến trình model của
chính nó nếu RAM khả dụng xuống dưới 1024 MiB. Khi đó `memory_guard.json`
ghi số đo tại thời điểm dừng; câu chưa chạy xong không được gán thời gian hay
đáp án giả. File `cpu_backend_probe.json` và `cpu_model_input_probe.json` chỉ
kiểm chứng backend/đầu vào, không phải kết quả inference model.
