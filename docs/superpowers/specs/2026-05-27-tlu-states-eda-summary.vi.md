# Đặc Tả EDA Dataset TLU States

Ngày cập nhật: 2026-05-27

## 1. Mục Tiêu

Tài liệu này diễn giải lại artifact EDA trong:

```text
research/agri_recognition/eda/outputs
```

Mục tiêu là khóa bối cảnh dữ liệu cho Stage 1 của nghiên cứu nhận diện nông
sản. Quyết định hiện tại: mỗi folder ảnh là một class độc lập.

## 2. Nguồn Dữ Liệu

Dataset gốc:

```text
data/tlu-states
```

Các thành phần chính:

- `images/`: ảnh được chia theo folder class.
- `annotations/`: XML annotation, không đầy đủ cho mọi class.
- `compositional-split-natural/`: split pair cũ, chưa phù hợp với bài toán
  30-class recognition.

## 3. Thống Kê Tổng Quan

Theo `audit_summary.json` và `audit_summary.md`:

| Chỉ số | Giá trị |
| --- | ---: |
| Folder-level classes | 30 |
| Image files | 6,325 |
| XML annotation files | 5,410 |
| Total files | 14,447 |
| Product groups | 5 |

Các định dạng ảnh hiện có:

| Extension | Số file |
| --- | ---: |
| `.jpg` | 6,147 |
| `.jpeg` | 108 |
| `.heic` | 51 |
| `.png` | 19 |

Ngoài ảnh còn có `.xml`, `.txt`, `.py`, `.t7`, và một file `.mov`. Pipeline
training Stage 1 chỉ nên đọc các extension ảnh hợp lệ.

## 4. Phân Bố Theo Product

| Product | Images | Tỷ lệ xấp xỉ |
| --- | ---: | ---: |
| potato | 2,322 | 36.7% |
| apple | 1,874 | 29.6% |
| grape | 1,231 | 19.5% |
| orange | 580 | 9.2% |
| strawberry | 318 | 5.0% |

Diễn giải:

- Dataset bị lệch mạnh về `potato` và `apple`.
- `strawberry` ít dữ liệu nhất ở cấp product.
- Không nên dùng accuracy tổng thể làm metric duy nhất; cần thêm macro-F1,
  balanced accuracy và per-class recall.

## 5. Phân Bố Theo Folder Class

Class lớn nhất:

- `other-potato`: 1,501 ảnh
- `newzealand_apple`: 666 ảnh
- `dalat-potato`: 645 ảnh

Class nhỏ nhất:

- `australia_orange`: 43 ảnh
- `china_grape`: 49 ảnh
- `chinese_grape`: 49 ảnh
- một số class chỉ có 50-59 ảnh

Tỷ lệ lệch giữa class lớn nhất và nhỏ nhất là khoảng 34.9 lần. Vì vậy split
train/val/test phải stratified theo folder label.

## 6. Vấn Đề Nhãn Cần Ghi Nhớ

Có các cặp tên gốc dễ gây nhầm:

- `china_*` và `chinese_*`
- `vietnam_*` và `vietnamese_*`
- folder dùng cả dấu gạch ngang và gạch dưới, ví dụ `china-potato` và
  `china_apple`

Quyết định Stage 1:

- Không gộp các folder này.
- Giữ nguyên mỗi folder là một class.
- Chỉ dùng `origin` và `product` làm metadata để phân tích lỗi.

Lý do: yêu cầu nghiên cứu hiện tại là recognition trên dataset đang có. Nếu gộp
folder quá sớm, bài toán bị đổi từ nhận diện class dataset sang nhận diện
product/origin tổng quát.

## 7. Annotation Và Split Cũ

XML annotation:

- Có 5,410 XML cho 6,325 ảnh.
- Một số folder thiếu XML hoàn toàn, ví dụ `dalat-strawberry`,
  `china_orange`, `chinese_grape`.
- XML nên được để dành cho ablation sau: crop theo bounding box hoặc so sánh
  full-image versus object-crop.

Split pair cũ:

- `train_pairs.txt`
- `val_pairs.txt`
- `test_pairs.txt`

Ba file này đều chỉ chứa năm pair:

- `china potato`
- `dalat potato`
- `other potato`
- `china strawberry`
- `dalat strawberry`

Kết luận: split pair cũ không đủ để train/evaluate bài toán 30 class.

## 8. Quyết Định Tiếp Theo Cho Stage 1

Stage 1 cần tạo split mới từ `images/`, không dùng split pair cũ.

Manifest cần có tối thiểu các cột:

```text
path,label,class_id,origin,product,extension
```

Split đề xuất:

- train: 70%
- val: 15%
- test: 15%

Ràng buộc:

- Stratified theo `label`.
- Cố định seed.
- Không để cùng một file xuất hiện ở nhiều split.
- Với class nhỏ, vẫn phải bảo đảm val/test có mẫu đại diện.

## 9. Metric Bắt Buộc

Các metric cần báo cáo trong paper:

- top-1 accuracy
- macro-F1
- balanced accuracy
- per-class recall
- confusion matrix

Phân tích bổ sung:

- accuracy theo product group;
- accuracy theo origin group;
- lỗi giữa các class cùng product nhưng khác origin;
- lỗi giữa các class ít ảnh và nhiều ảnh.

## 10. Kết Luận Nghiên Cứu Từ EDA

Bài toán không phải retrieval và không nên bắt đầu bằng SWAT pipeline gốc. Bài
toán phù hợp nhất hiện tại là 30-class folder-level agricultural recognition.

SWAT có thể được tái sử dụng ở mức ý tưởng và một số module kỹ thuật:

- CLIP/OpenCLIP loading;
- prompt/text-feature initialization;
- linear probing;
- AdamW fine-tuning;
- augmentation ablation như CutMix/MixUp;
- metric và confusion matrix.

Phần LAION retrieval không còn là trung tâm của nghiên cứu này.
