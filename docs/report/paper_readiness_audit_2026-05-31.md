# Audit mức sẵn sàng viết paper

Ngày audit: 2026-05-31
Workspace: `C:\Users\USER\Desktop\SWAT`

## Kết luận

Repo **chưa sẵn sàng để viết phần Results như một kết quả khoa học đáng tin
cậy**. Có thể bắt đầu viết khung bài báo, mô tả bài toán và phần phương pháp dự
kiến, nhưng chưa được dùng `70.40% ± 1.63%` làm kết quả chính thức.

Nguyên nhân chặn paper là split hiện tại bị leakage theo nội dung ảnh. Split
không trùng path nhưng có ảnh byte-identical đi xuyên train, validation và test.

## Bằng chứng đã kiểm chứng

### Dataset và protocol

| Thuộc tính | Giá trị |
| --- | ---: |
| Tổng ảnh giải mã thành công | 6,325 |
| Lỗi giải mã hoặc file thiếu | 0 |
| Raw folders | 30 |
| Canonical labels hiện tại | 24 |
| Nội dung ảnh SHA-256 duy nhất | 5,878 |
| Số dòng dư do ảnh byte-identical | 447 |

Sáu cặp raw folder được gộp về canonical label:

- `china_apple` và `chinese_apple`
- `china_grape` và `chinese_grape`
- `china_orange` và `chinese_orange`
- `vietnam_apple` và `vietnamese_apple`
- `vietnam_grape` và `vietnamese_grape`
- `vietnam_orange` và `vietnamese_orange`

Các folder alias phần lớn chứa bản sao byte-identical. Ví dụ ba cặp
`china/chinese` trùng `100%`; `vietnamese_grape` có toàn bộ 50 ảnh nằm trong
`vietnam_grape`. Vì vậy protocol chính nên là **24 canonical classes sau
deduplication**, không phải 30 raw folders. Protocol 30 raw folders chỉ phù hợp
làm ablation về data cleaning.

### Leakage trong split hiện tại

| Kiểm tra | Kết quả |
| --- | ---: |
| Train / validation / test | 4,429 / 948 / 948 |
| Path overlap | 0 |
| Nhóm SHA-256 đi xuyên split | 194 |
| Validation có bản sao trong train | 89 / 948 = 9.39% |
| Test có bản sao trong train | 79 / 948 = 8.33% |
| Nhóm hash có canonical-label conflict | 1 |

Nhóm conflict đã thấy chứa cùng nội dung ảnh nhưng hai nhãn `japan_apple` và
`newzealand_apple`. Cần review thủ công rồi loại hoặc sửa nhãn trước khi chia
split mới.

### Kết quả hiện tại chỉ dùng cho exploratory analysis

Metric đã được tái tính độc lập từ 10 confusion matrix và khớp `metrics.json`
tới sai số số học.

| Cấu hình | Top-1 Accuracy | Balanced Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| CLIP zero-shot | 41.46% | 27.06% | 23.63% |
| CLIP 2-stage AdamW, 5 seeds | 67.36% ± 2.05% | 49.67% ± 2.92% | 46.70% ± 3.26% |
| CLIP 2-stage custom Muon, 5 seeds | 70.40% ± 1.63% | 57.63% ± 3.37% | 54.88% ± 3.87% |
| Chênh lệch Muon - AdamW | +3.04 | +7.95 | +8.18 |

Kiểm định cặp trên đúng năm seed cho tín hiệu dương, nhưng chưa phải kết luận
cuối: chỉ có một split cố định, split đó bị leakage, và hyperparameter chưa được
tune trên validation theo optimizer.

Product-level accuracy đã gần bão hòa: AdamW `99.75% ± 0.06%`, Muon
`99.49% ± 0.22%`. Bài toán chính thực tế là phân biệt origin/product pair, không
phải chỉ nhận dạng năm loại nông sản.

## Audit code

### Có thể tái sử dụng

- `datasets/tlu_states_dataset.py`: loader ảnh hoạt động, gồm HEIC support.
- `experiments/clip_baseline_2stage.py`: pipeline CLIP recognition 2-stage chạy
  được và lưu config, checkpoint, metric, confusion matrix.
- `experiments/run_multi_seeds.py`: điều phối seed tuần tự và tính sample
  standard deviation đúng.
- `utils/losses.py`: `BalancedSoftmaxLoss` phù hợp để giữ lại cho ablation.
- `utils/optimizers.py`: custom Muon chạy được ở mức exploratory.
- Bộ test hiện tại: `13` test đều pass.

### Blocker và rủi ro

1. `datasets/tlu_states_splits.py` shuffle từng path trong từng class, không
   group theo hash. Đây là nguyên nhân leakage.
2. `datasets/tlu_states_manifest.py` đổi protocol 30 thành 24 class nhưng tài
   liệu gốc vẫn mô tả 30 class. Cần chốt protocol và cập nhật đồng bộ.
3. Custom Muon đang áp dụng lên cả `visual.proj` và `conv1.weight`. Repo Muon
   chính thức khuyến nghị Muon cho hidden weights, AdamW cho embedding, head,
   gain và bias. Cần ablation grouping và LR sweep.
4. `set_seed()` chưa bật deterministic algorithms, chưa cấu hình DataLoader
   `generator` và `worker_init_fn`. Seed hiện có ích nhưng chưa đủ để tuyên bố
   tái lập nghiêm ngặt.
5. Latency đang đo cả vòng test bằng wall-clock, không warmup và không CUDA
   synchronize. Chỉ số latency hiện tại không dùng được cho RQ3.
6. `run_multi_seeds.py` bỏ qua seed thiếu metric nhưng vẫn ghi
   `summary_5_seeds.json`. Cần fail-fast hoặc ghi rõ completed seed count.
7. `artifacts/results/` và CSV bị ignore. Checkpoint lớn có thể tiếp tục ignore,
   nhưng lightweight config, split hash và summary phải có bản versioned.
8. Chưa có DINOv3, hybrid, traditional baseline, ablation hoàn chỉnh, prediction
   CSV, confidence calibration, VRAM profiling hoặc practical demo inference.

## Hai hướng xử lý

### Hướng A: giữ 30 raw folders

Không khuyến nghị làm protocol chính. Một số folder là alias và chứa bản sao
ảnh, nên mô hình bị yêu cầu học ranh giới nhãn không có cơ sở thị giác.

Giá trị phù hợp: ablation `raw labels without canonicalization`.

### Hướng B: 24 canonical classes và deduplicate theo nội dung

Khuyến nghị làm protocol chính. Giữ nguyên dataset nguồn, bổ sung metadata
`raw_folder`, `canonical_label`, `content_sha256`, xử lý conflict và chia split
theo group hash.

Độ phức tạp:

- SHA-256 audit: thời gian `O(B)` với `B` là tổng byte ảnh, bộ nhớ `O(N)`.
- Group-stratified split: thời gian `O(N log N)`, bộ nhớ `O(N)`.
- Near-duplicate audit: nếu so sánh mọi cặp sẽ là `O(N^2)`; nên dùng perceptual
  hash và bucket/index để screening trước khi review thủ công.

## Mức sẵn sàng paper

| Phần paper | Trạng thái |
| --- | --- |
| Problem statement | Có thể viết |
| Related work | Có thể viết |
| Dataset description | Viết nháp, chờ protocol sạch |
| Method description | Viết nháp, không claim novelty quá mức |
| Main results | Chưa được dùng |
| Ablation | Chưa đủ |
| Practical prediction | Chưa đủ |
| Reproducibility package | Chưa đủ |

## Nguồn kỹ thuật công khai

- SWAT CVPR 2025:
  https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Few-Shot_Recognition_via_Stage-Wise_Retrieval-Augmented_Finetuning_CVPR_2025_paper.html
- OpenAI CLIP repository: https://github.com/openai/CLIP
- DINOv3 repository: https://github.com/facebookresearch/dinov3
- Muon official repository: https://github.com/KellerJordan/Muon
- PyTorch reproducibility note:
  https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch AdamW documentation:
  https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
