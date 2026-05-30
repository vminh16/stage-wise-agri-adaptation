# CLIP 2-Stage Baseline Adaptation: Scientific & Technical Specification

Tài liệu này đặc tả chi tiết logic kỹ thuật, cơ sở toán học, thiết lập tối ưu hóa và quy trình thực hiện của công cụ huấn luyện hai giai đoạn (`clip_baseline_2stage.py`) áp dụng cho bài toán Nhận dạng Nông sản cấp thư mục (Agricultural Folder-Level Recognition) trên tập dữ liệu mất cân bằng nặng `tlu-states`.

---

## 1. Tổng quan Kiến trúc & Mục tiêu (Objective)

Mục tiêu cốt lõi của thuật toán là tinh chỉnh visual encoder của mô hình CLIP (ở đây là `ViT-B/32`) để thích ứng với miền dữ liệu nông sản (domain adaptation), đồng thời xử lý triệt để hiện tượng mất cân bằng lớp cực kỳ nghiêm trọng (lớp lớn nhất gấp 34.9 lần lớp nhỏ nhất) mà không cần truy cập vào dữ liệu truy hồi bên ngoài.

Thuật toán kế thừa ý tưởng cốt lõi của bài báo **SWAT (CVPR 2025)**, thực thi quy trình thích ứng miền qua **2 Giai đoạn (2 Stages)**:
1. **Stage 1 (Feature Adaptation):** Tinh chỉnh visual encoder song song với classifier head bằng kỹ thuật tăng cường ảnh **CutMix** và hàm lỗi hiệu chỉnh phân phối **Balanced Softmax Loss**. Sau đó áp dụng **WiSE-FT** (Weight Ensembling) và **Tau Normalization** để tối đa hóa tính tổng quát hóa và chống quá khớp (overfitting).
2. **Stage 2 (Balanced Probing):** Đóng băng hoàn toàn visual encoder và huấn luyện lại lớp phân loại tuyến tính từ đầu trên một tập con few-shot cân bằng hoàn hảo ($K$-shot) để khôi phục ranh giới quyết định công bằng đối với cả lớp thiểu số (tail classes).

---

## 2. Đặc tả Giao diện Đầu vào / Đầu ra (Inputs / Outputs)

### A. Đầu vào (Inputs)
1. **Tập ảnh nông sản cục bộ (`data/tlu-states/images/`):** Gồm 6,325 ảnh, phân bố trong 30 thư mục con (30 classes độc lập).
2. **Các tệp phân chia splits CSV phẳng (`artifacts/splits/`):**
   - `train.csv` (70%): Phục vụ huấn luyện.
   - `val.csv` (15%): Phục vụ đánh giá định kỳ và lưu checkpoint tốt nhất.
   - `test.csv` (15%): Phục vụ đánh giá khoa học cuối cùng.
   - *Mỗi dòng chứa:* `path, label, class_id, origin, product, extension`.
3. **Mẫu Prompt Template chuẩn hóa:**
   - Sử dụng một template duy nhất chống nhiễu: `"a photo of agricultural product {label}"` (với `{label}` là tên thư mục đã được làm sạch ký tự đặc biệt).

### B. Đầu ra (Outputs - `/artifacts/results/`)
1. `config.json`: Lưu trữ toàn bộ siêu tham số chạy thực nghiệm.
2. `loss_curve.png`: Biểu đồ biểu diễn đường cong suy giảm Loss của tập train và val.
3. `metrics.json`: Báo cáo chi tiết các chỉ số: Top-1 Accuracy, Balanced Accuracy (Average Class Accuracy), Macro-F1 Score, Inference Latency (độ trễ), cùng Precision, Recall, F1 cụ thể cho từng lớp trong số 30 lớp nông sản.
4. `confusion_matrix.csv` & `confusion_matrix.png`: Dữ liệu thô và hình ảnh heatmap trực quan hóa ma trận nhầm lẫn 30x30.
5. `stage1_model.pth` & `stage2_model.pth`: Trọng số checkpoint PyTorch của mô hình sau từng giai đoạn.

---

## 3. Cơ sở Toán học & Logic Thực thi chi tiết

### Giai đoạn 0: Khởi tạo Trọng số cosine (Zero-Shot Initialization)
Thay vì khởi tạo ngẫu nhiên classifier head, chúng ta trích xuất vector đặc trưng văn bản (Text Embeddings) từ nhánh Text Tower đóng băng của CLIP.
Gọi $T_c$ là vector đặc trưng của prompt cho lớp $c$, được chuẩn hóa:
$$W_c = \frac{E_{text}(T_c)}{\|E_{text}(T_c)\|_2}$$
Bộ phân loại tuyến tính không bias (bias-free linear head) được khởi tạo bằng ma trận trọng số $W \in \mathbb{R}^{C \times D}$ với $C=30$ và $D=512$. Độ tương đồng cosine giữa đặc trưng ảnh $v$ và trọng số lớp $W_c$ định nghĩa logits dự đoán:
$$\text{logits}_c = \tau_{temp} \cdot \langle v, W_c \rangle$$

---

### Giai đoạn 1: Feature Adaptation (Fine-Tuning visual encoder)

Trong giai đoạn này, visual encoder được mở khóa cập nhật gradient (`requires_grad = True`), còn Text Encoder được khóa cứng (`lock_text_tower`) để bảo toàn biểu diễn ngữ nghĩa.

#### A. Thuật toán Tăng cường Dữ liệu CutMix
Để chống quá khớp trên tập dữ liệu nông sản cục bộ nhỏ, CutMix được áp dụng với xác suất $p=0.5$. Một vùng hình chữ nhật $B = (x_1, y_1, x_2, y_2)$ được cắt từ ảnh nguồn $x_B$ và dán đè lên ảnh đích $x_A$.
Tỷ lệ phối trộn ảnh thực tế $\lambda$ được tính dựa trên diện tích vùng cắt:
$$\lambda = 1 - \frac{\text{Area}(B)}{\text{Area}(x_A)}$$
Hệ số CutMix Area $\lambda$ được lấy mẫu từ phân phối Beta: $\lambda \sim \text{Beta}(\beta, \beta)$ với $\beta = 1.0$.
Nhãn mục tiêu phối trộn tương ứng là:
$$\text{Loss}_{\text{CutMix}} = \lambda \cdot \mathcal{L}(f(x), y_A) + (1 - \lambda) \cdot \mathcal{L}(f(x), y_B)$$

#### B. Hàm tổn thất Balanced Softmax Loss
Để chế ngự sự mất cân bằng lớp cực đoan, chúng ta áp dụng Balanced Softmax Loss. Gọi $n_c$ là số lượng mẫu của lớp $c$ trong tập huấn luyện. Xác suất tiên nghiệm (prior probability) được tính:
$$\pi_c = \frac{n_c}{\sum_{j} n_j}$$
Hàm lỗi điều chỉnh logits dự đoán bằng cách cộng thêm log xác suất tiên nghiệm của mỗi lớp, giúp kéo giãn khoảng cách phân tách và bù trừ ranh giới quyết định lệch về phía lớp đa số:
$$\mathcal{L}_{BS}(y, \hat{y}) = - \log \frac{e^{\hat{y}_c + \log \pi_c}}{\sum_{j} e^{\hat{y}_j + \log \pi_j}}$$

#### C. Tối ưu hóa & Lịch trình Học tập (Optimizer & LR Scheduler)
- **Optimizer:** AdamW.
- **Visual Encoder LR:** Rất nhỏ ($1 \times 10^{-6}$ đến $5 \times 10^{-6}$) để cập nhật tinh vi các đặc trưng hình ảnh mà không phá vỡ cấu trúc biểu diễn pretrained chất lượng cao của foundation model.
- **Classifier Head LR:** Lớn hơn ($1 \times 10^{-4}$) để thích ứng nhanh với phân bố logits nông sản mới.
- **Warmup & Decay:** Linear Warmup trong 50 iterations đầu tiên, kết hợp Cosine Annealing learning rate decay để đảm bảo độ hội tụ mượt mà.

#### D. Tích hợp Trọng số WiSE-FT (Weight Ensembling)
Để phục hồi khả năng tổng quát hóa mạnh mẽ của mô hình zero-shot ban đầu và tránh hiện tượng quên thảm họa (catastrophic forgetting), chúng ta thực hiện nội suy tuyến tính trọng số của mô hình zero-shot gốc $\theta_{zs}$ và mô hình đã được fine-tune $\theta_{ft}$:
$$\theta_{wise} = (1 - \alpha) \cdot \theta_{zs} + \alpha \cdot \theta_{ft}$$
Hệ số phối trộn $\alpha = 0.5$ mang lại sự cân bằng tối ưu giữa độ chính xác trên tập dữ liệu đích và tính robust chống phân phối lệch (out-of-distribution robustness).

#### E. Chuẩn hóa Tau Normalization
Để cân bằng độ dài vector đặc trưng lớp của classifier head (tránh việc các lớp đa số có độ dài vector trọng số quá lớn lấn át các lớp thiểu số), chúng ta chia chuẩn hóa trọng số theo lũy thừa $\tau$:
$$W_c^{\text{norm}} = \frac{W_c}{\|W_c\|_2^{\tau}}$$
Với $\tau = 0.6$ là hệ số chuẩn hóa chuẩn trong phân loại phân phối đuôi dài (long-tailed distribution).

---

### Giai đoạn 2: Classifier Retraining (Balanced Probing)

Giai đoạn này đóng băng hoàn toàn visual encoder đã được thích ứng ở Stage 1 để bảo vệ đặc trưng ảnh trích xuất.

#### A. Trích xuất Tập Balanced Few-Shot ($K$-Shot)
Từ tập huấn luyện cực kỳ mất cân bằng, thuật toán lọc ra một tập con cân bằng tuyệt đối bằng cách lấy ngẫu nhiên và cố định đúng $K = 16$ mẫu cho mỗi lớp trong số 30 lớp nông sản (tổng cộng 480 mẫu huấn luyện). $K=16$ được chọn tối ưu vì lớp thiểu số nhỏ nhất của chúng ta có tối thiểu 31 mẫu trong tập train.

#### B. Huấn luyện lại Classifier Head
Khởi tạo lại classifier head và huấn luyện hội tụ hoàn toàn bằng tối ưu hóa AdamW (Learning Rate $1 \times 10^{-3}$) kết hợp Cosine Annealing decay. Do tập huấn luyện lúc này đã cân bằng tuyệt đối, chúng ta sử dụng hàm lỗi tiêu chuẩn **Cross Entropy Loss**:
$$\mathcal{L}_{CE}(y, \hat{y}) = - \log \frac{e^{\hat{y}_c}}{\sum_{j} e^{\hat{y}_j}}$$
Việc huấn luyện lại trên tập dữ liệu cân bằng tuyệt đối giúp classifier head tái lập ranh giới phân tách công bằng giữa các lớp nông sản, gia tăng vượt bậc chỉ số **Balanced Accuracy** và **Macro-F1 Score** trên tập kiểm thử test.
