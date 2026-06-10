# RQ3 Practical Prediction Runbook

## Mục tiêu

RQ3 đo khả năng dự đoán thực tế của cấu hình CLIP + Muon đầy đủ trên test split sạch. Pha này không thay thế RQ1/RQ2; nó tạo thêm bằng chứng phục vụ phần triển khai thực tế trong paper:

- Dự đoán top-k cho từng ảnh test.
- Độ tin cậy top-1 và hiệu chỉnh xác suất qua calibration bins/ECE.
- Các lỗi có độ tự tin cao để phân tích failure cases.
- Các lỗi top-1 được xếp hạng theo confidence, không phụ thuộc ngưỡng tuyệt đối.
- Các nhóm lỗi theo `product`, `origin`, `extension`.
- Figure phân phối confidence và reliability/calibration curve.

## Cấu hình chạy chính thức

Script:

```bat
scripts\run_rq3_clip_prediction.bat
```

Cấu hình mặc định:

- Model: `CLIP ViT-B/32`
- Optimizer: `Muon`
- Stage 1: `5` epochs, `BalancedSoftmax`, `CutMix`, WiSE-FT, Tau normalization.
- Stage 2: `10` epochs, balanced 16-shot probing.
- Seed: `42`
- Checkpoint policy: `stage2`
- Prediction export: `--save-predictions --top-k 3`

Lý do dùng một seed đại diện: RQ1/RQ2 đã trả lời độ ổn định đa seed. RQ3 tập trung vào minh họa thực tế và phân tích lỗi ở mức từng ảnh, nên cần checkpoint cụ thể để truy xuất dự đoán và ví dụ minh họa.

## Artifact đầu ra

Thư mục chính:

```text
artifacts/results/rq3_clip_muon_full_seed42/
```

Artifact từ training seed:

- `seed_42/config.json`: cấu hình, split provenance, hash split.
- `seed_42/metrics.json`: accuracy, balanced accuracy, macro-F1, latency, peak VRAM.
- `seed_42/confusion_matrix.csv`
- `seed_42/confusion_matrix.png`
- `seed_42/stage2_model.pth`
- `seed_42/predictions_test.csv`: bảng dự đoán từng ảnh.

Artifact từ phân tích RQ3:

- `seed_42/rq3_analysis/prediction_summary.json`: top-1, top-3, ECE, confidence summary.
- `seed_42/rq3_analysis/paper_table_rq3.csv`: hàng số liệu đưa trực tiếp vào bảng paper.
- `seed_42/rq3_analysis/calibration_bins.csv`: dữ liệu vẽ reliability diagram.
- `seed_42/rq3_analysis/failure_cases.csv`: lỗi tự tin cao và đúng nhưng thiếu tự tin.
- `seed_42/rq3_analysis/ranked_error_cases.csv`: top lỗi theo confidence để chọn failure cases kể cả khi mô hình under-confident.
- `seed_42/rq3_analysis/confusion_pairs.csv`: các cặp nhầm lẫn phổ biến.
- `seed_42/rq3_analysis/error_by_product.csv`
- `seed_42/rq3_analysis/error_by_origin.csv`
- `seed_42/rq3_analysis/error_by_extension.csv`
- `seed_42/rq3_analysis/prediction_examples.csv`: ảnh đề xuất để minh họa qualitative examples.
- `seed_42/rq3_analysis/calibration_curve.png`
- `seed_42/rq3_analysis/confidence_histogram.png`

## Mapping sang paper

| Thành phần paper | Artifact |
| :--- | :--- |
| Bảng RQ3 Practical Prediction | `paper_table_rq3.csv`, `prediction_summary.json`, `metrics.json` |
| Figure calibration/reliability | `calibration_curve.png`, `calibration_bins.csv` |
| Figure confidence đúng/sai | `confidence_histogram.png` |
| Bảng failure cases | `failure_cases.csv`, `confusion_pairs.csv` |
| Bảng lỗi xếp hạng theo độ tự tin | `ranked_error_cases.csv` |
| Minh họa qualitative examples | `prediction_examples.csv` |
| Phân tích domain shift nhóm ảnh | `error_by_product.csv`, `error_by_origin.csv`, `error_by_extension.csv` |

## Diễn giải confidence

`top1_confidence` trong `predictions_test.csv` là raw softmax trên logits của classifier Stage 2, chưa qua post-hoc calibration. Nếu confidence trung bình thấp nhưng accuracy cao, cần diễn giải đó là hiện tượng under-confidence của head phân loại; không nên dùng trực tiếp ngưỡng tuyệt đối như `0.8` để quyết định tự động trong deployment nếu chưa fit temperature scaling trên validation set.

## Lệnh kiểm tra trước khi chạy full

```bat
scripts\run_rq3_clip_prediction.bat dryrun
```

Smoke test ngắn:

```bat
scripts\run_rq3_clip_prediction.bat smoke
```

Smoke artifact chỉ dùng để kiểm tra pipeline, không dùng làm kết quả paper.
