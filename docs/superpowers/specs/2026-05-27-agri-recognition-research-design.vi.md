# Đặc tả nghiên cứu nhận dạng nông sản theo folder class

Lần kiểm tra cuối: 2026-05-27 từ repository nội bộ và các nguồn công khai.

## 1. Vị thế nghiên cứu

Dự án này điều chỉnh codebase SWAT từ **retrieval-augmented few-shot recognition** sang **recognition-centered agricultural product classification**.

Đóng góp gốc của SWAT không được sao chép trực tiếp. Bài SWAT ban đầu truy hồi ảnh tiền huấn luyện từ bên ngoài và dùng quy trình hai giai đoạn: trước tiên fine-tune trên dữ liệu trộn (retrieved + few-shot), sau đó retrain classifier trên dữ liệu few-shot để giảm domain gap và mất cân bằng. Trong dự án này, thành phần external retrieval bị loại bỏ vì nhiệm vụ được giao là nhận dạng nông sản trên bộ dữ liệu đã cung cấp. Ý tưởng có thể tái sử dụng là **cấu trúc stage-wise adaptation**, không phải pipeline truy hồi LAION.

Tên đề tài chính dự kiến:

> Stage-Wise Foundation Model Adaptation for Agricultural Folder-Level Recognition

## 2. Nguồn bối cảnh

Nguồn công khai đã kiểm chứng:

- Bài SWAT: "Few-Shot Recognition via Stage-Wise Retrieval-Augmented Finetuning", CVPR 2025, trang 15086-15097: https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Few-Shot_Recognition_via_Stage-Wise_Retrieval-Augmented_Finetuning_CVPR_2025_paper.html
- SWAT arXiv: https://arxiv.org/abs/2406.11148
- CLIP official repository: https://github.com/openai/CLIP
- DINOv3 official page: https://ai.meta.com/research/dinov3/
- DINOv3 official repository: https://github.com/facebookresearch/dinov3
- DINOv3 arXiv: https://arxiv.org/abs/2508.10104
- AdamW PyTorch documentation: https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html
- AdamW paper: https://arxiv.org/abs/1711.05101
- Muon official repository: https://github.com/KellerJordan/Muon

Nguồn trong repository nội bộ:

- `README.md`, `REPO_SPEC.md`, `main.py`, `utils/parser.py`, `utils/training.py`, `utils/dataloader.py`
- Dataset root mới: `data/tlu-states`

## 3. Bối cảnh dữ liệu

Thư mục `data/` hiện đã được thay bằng dataset mới:

- `data/tlu-states/images`
- `data/tlu-states/annotations`
- `data/tlu-states/compositional-split-natural`
- `data/tlu-states-20260527T084608Z-3-001.zip`

Trạng thái git quan trọng:

- Các thư mục metadata SWAT cũ dưới `data/` đang bị đánh dấu deleted.
- Thư mục mới `data/tlu-states/` đang là untracked.
- File zip bị ignore theo rule `*.zip` của repository.

Thống kê dataset quan sát được:

- File dạng ảnh: tổng 6,325
  - `.jpg`: 6,147
  - `.jpeg`: 108
  - `.heic`: 51
  - `.png`: 19
- File annotation XML: 5,410
- File `.txt` kiểu YOLO: 2,703
- File khác gồm `.t7`, `.py`, và một `.mov`.

Các lớp trong thư mục ảnh là label ghép, có thể tách thành origin/state và product:

| Product | Raw origin/product folders | Image count |
| --- | --- | ---: |
| apple | america, china, chinese, japan, netherlands, newzealand, southafrica, vietnam, vietnamese | 1,874 |
| grape | america, china, chinese, japan, korea, southafrica, vietnam, vietnamese | 1,231 |
| orange | america, australia, china, chinese, japan, korea, vietnam, vietnamese | 580 |
| potato | china, dalat, other | 2,322 |
| strawberry | china, dalat | 318 |

Mẫu annotation XML dùng object name là `fruit`; 200 file XML đầu tiên có tổng cộng 704 object `fruit`. Vì vậy XML hữu ích cho ablation localization/cropping, không phải label product.

Các file `compositional-split-natural/{train,val,test}_pairs.txt` đều chứa cùng 5 cặp:

- `china potato`
- `dalat potato`
- `other potato`
- `china strawberry`
- `dalat strawberry`

Split này không đủ cho phân loại đầy đủ 30 thư mục raw. Cần một bộ sinh split có thể tái lập (reproducible).

## 4. Định nghĩa bài toán

### Bài toán chính: Nhận dạng class theo folder

Cho ảnh nông sản, dự đoán class thô theo tên folder:

```text
america_apple, china-potato, dalat-strawberry, ...
```

Đây là bài toán cốt lõi của Stage 1 vì quyết định hiện tại là coi mỗi folder
trong `data/tlu-states/images` là một class độc lập. Model vì vậy dự đoán 30
class.

### Phân tích phụ: Nhóm product

Product được tách từ tên folder:

```text
apple, grape, orange, potato, strawberry
```

Nhóm product dùng cho phân tích metric và ablation, không phải label train
chính trong Stage 1.

### Bài toán tùy chọn: Nhận dạng origin/state

Cho ảnh, dự đoán riêng origin/state, ví dụ:

```text
america, china, dalat, japan, vietnam
```

Bài toán này chỉ nên báo cáo sau khi đã chuẩn hóa nhãn, vì dataset có label trùng nghĩa như `china`/`chinese` và `vietnam`/`vietnamese`.

## 5. Câu hỏi nghiên cứu

### RQ1. So sánh mô hình

CLIP-first, DINOv3 và hybrid foundation-model khác nhau thế nào so với baseline phân loại ảnh truyền thống cho bài toán nhận dạng nông sản theo class folder?

So sánh bắt buộc:

- CLIP zero-shot
- CLIP linear probing
- CLIP fine-tuning
- DINOv3 frozen-feature linear probing
- DINOv3 fine-tuning hoặc adapter tuning
- Hybrid CLIP+DINOv3 late fusion
- Baseline truyền thống: ResNet50 hoặc ConvNeXt-Tiny

Chỉ số chính:

- Accuracy
- Macro-F1
- Per-class recall
- Confusion matrix

### RQ2. Ablation Study

Thiết kế nào là nguyên nhân của thay đổi hiệu năng?

Ablation bắt buộc:

- Backbone: CLIP vs DINOv3
- Optimizer: AdamW vs Muon (khi phù hợp kỹ thuật)
- Chế độ huấn luyện: frozen features vs fine-tuning
- Lịch huấn luyện: single-stage vs stage-wise adaptation
- Input: ảnh đầy đủ vs XML-bbox crop (nơi có annotation)
- Dữ liệu: full-data vs few-shot subsets

### RQ3. Dự đoán thực tế

Model đã huấn luyện có dự đoán đáng tin cậy trên ảnh nông sản thực tế không?

Đánh giá bắt buộc:

- Accuracy và macro-F1 trên test hold-out
- Top-1 và top-3 predictions
- Confidence scores
- Phân tích lỗi theo lighting, background, occlusion, multiple objects, và các sản phẩm nhìn tương tự
- Thời gian suy luận (inference time) mỗi ảnh

## 6. Các hướng nghiên cứu

### Track A: CLIP First

Mục đích: baseline nhanh nhất và tái sử dụng gần nhất codebase SWAT.

Dùng CLIP/OpenCLIP image encoder và text prompts từ tên lớp. Với nhận dạng product, prompt nên đơn giản, dễ tái lập:

```text
a photo of an apple
a photo of grapes
a photo of an orange
a photo of a potato
a photo of a strawberry
```

Với pair recognition, prompt có thể thêm origin/state:

```text
a photo of a china potato
a photo of a dalat strawberry
```

Chi phí triển khai dự kiến: thấp đến trung bình.

Phần code tái sử dụng chính:

- `utils/extras.py`
- `utils/prompt.py`
- `utils/models.py`
- `utils/training.py`
- `testing.py`

### Track B: DINOv3 Recognition

Mục đích: hướng chính cho bài toán nhận dạng nông sản.

DINOv3 phù hợp hơn CLIP khi bài toán trọng tâm là nhận dạng thị giác và text prompt không phải yếu tố trung tâm. Trước hết cần đánh giá DINOv3 như bộ trích xuất đặc trưng (frozen feature) với linear head. Fine-tuning chỉ nên thêm sau khi baseline frozen-feature ổn định.

Chi phí triển khai dự kiến: trung bình đến cao.

Thay đổi cần thiết:

- Thêm branch model engine cho DINOv3.
- Đầu vào classifier có kích thước động.
- Bỏ phụ thuộc vào CLIP text prompt đối với DINOv3.
- Thêm script trích xuất đặc trưng và huấn luyện DINOv3.

### Track C: Hybrid CLIP + DINOv3

Mục đích: hệ thống cuối cùng mạnh nhất nếu Track A và Track B đều chạy tốt.

Cách hybrid khuyến nghị: late fusion.

- Tính CLIP logits.
- Tính logits của classifier DINOv3.
- Kết hợp xác suất bằng hệ số hiệu chỉnh trên validation:

```text
P_final = alpha * P_DINOv3 + (1 - alpha) * P_CLIP
```

Cách này tránh thay đổi kiến trúc sâu và tạo ablation rõ ràng so với CLIP-only và DINOv3-only.

## 7. Quyết định optimizer

Optimizer chính: AdamW.

Lý do:

- Đã được hỗ trợ trong repo SWAT.
- Ổn định cho fine-tuning và training classifier.
- Có implementation chính thức trong PyTorch.

Optimizer phụ: Muon cho ablation.

Ràng buộc:

- Không dùng Muon một cách “mù” cho toàn bộ tham số.
- Repo Muon khuyến nghị dùng Muon cho hidden weights và dùng AdamW-style cho các tham số khác như heads, embeddings, gains, và biases.
- Vì vậy Muon chỉ phù hợp sau khi các baseline AdamW hoàn chỉnh.

## 8. Cách tái dùng SWAT mà không gây hiểu sai

Không được nói phương pháp mới là SWAT nguyên trạng.

Cách diễn đạt đúng:

- SWAT gợi ý chiến lược stage-wise adaptation cho few-shot recognition.
- Dự án này loại bỏ retrieval vì nhiệm vụ là agricultural recognition.
- Đóng góp mới là điều chỉnh ý tưởng stage-wise cho nhận dạng nông sản với CLIP, DINOv3 và hybrid foundation-model recognition.

Cách diễn đạt sai:

- “Chúng tôi dùng SWAT retrieval” nếu không sử dụng LAION/external retrieval.
- “Recognition thay cho retrieval” mà không giải thích mô hình mới là bài toán supervised recognition.

## 9. Cấu trúc bài báo dự kiến

1. Introduction
   - Bài toán nhận dạng nông sản.
   - Thách thức: dữ liệu gán nhãn theo domain hạn chế, mất cân bằng lớp, biến thiên origin/product.
   - Động lực từ SWAT: stage-wise adaptation có thể cải thiện chuyển giao foundation model.

2. Related Work
   - Few-shot recognition và SWAT.
   - CLIP/OpenCLIP cho zero-shot và linear-probe recognition.
   - DINOv3/self-supervised vision foundation models.
   - Optimizers cho fine-tuning: AdamW và Muon.

3. Dataset
   - Mô tả `tlu-states`.
   - Báo cáo 6,325 ảnh, 5 products, 30 thư mục origin-product, 5,410 XML annotations.
   - Giải thích cách tạo split.

4. Method
   - CLIP-first baseline.
   - DINOv3 recognition.
   - Hybrid late fusion.
   - Stage-wise adaptation không có retrieval.

5. Experiments
   - RQ1 model comparison.
   - RQ2 ablations.
   - RQ3 practical prediction.

6. Results and Discussion
   - Các chỉ số tổng hợp.
   - Phân tích theo lớp.
   - Failure cases.
   - Khả năng triển khai.

7. Conclusion
   - Tóm tắt model tốt nhất và hạn chế.

## 10. Tiêu chí hoàn thành

Dự án sẵn sàng viết bài khi có:

- Bộ sinh split cho `tlu-states` có thể tái lập.
- Ít nhất một baseline CLIP ổn định.
- Ít nhất một baseline DINOv3 ổn định.
- Một lần chạy hybrid hoặc lý do rõ ràng để không dùng hybrid.
- Bảng ablation hoàn chỉnh.
- Demo dự đoán thực tế hoặc batch inference script.
- Log rõ ràng và file CSV kết quả cho mọi con số báo cáo.
