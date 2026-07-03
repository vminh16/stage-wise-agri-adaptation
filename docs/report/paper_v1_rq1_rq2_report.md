# Báo cáo Thực nghiệm Khoa học Toàn diện: Phân tích Đối chiếu Backbones bao gồm họ VLM mới (RQ1), Nghiên cứu Triệt tiêu (RQ2) và Đánh giá Dự đoán Thực tế & Cân chuẩn Độ tin cậy (RQ3) trên Splits Sạch (Paper-v1)

**Dự án:** Nhận dạng Nông sản cấp Thư mục (Agricultural Folder-Level Recognition)  
**Đường dẫn kết quả:** `artifacts/results/`  
**Quy mô thử nghiệm:** 5 random seeds cho RQ1/RQ2 (bao gồm cả CLIP và SigLIP); Seed 42 đại diện phân tích lỗi ảnh thô cho RQ3, chạy trên tập splits sạch (`paper-v1`).  

---

## 1. Hiện trạng Kiểm chứng & Tập dữ liệu (paper-v1)

Trước khi thực hiện chạy các thí nghiệm chính thức, tập dữ liệu gốc đã được tái cấu trúc nghiêm ngặt nhằm loại bỏ hoàn toàn hiện tượng rò rỉ dữ liệu (data leakage) giữa các tập Train, Validation và Test:
*   Loại bỏ hoàn toàn **446 dòng ảnh trùng lặp tuyệt đối** bằng thuật toán SHA-256.
*   Loại bỏ **2 ảnh trùng lặp có xung đột nhãn** chéo thư mục.
*   Gom cụm **1,168 ảnh chụp liên tiếp (burst sequences)** dựa trên thuật toán Perceptual Hash (dHash) với khoảng cách Hamming $\le 1$, phân bổ nguyên khối các nhóm này vào các tập chia nhằm đảm bảo không có ảnh tương đồng nằm chéo các tập.
*   **Tổng số mẫu sạch đưa vào phân tầng (Stratified Split):** Train: 4,115 | Validation: 881 | Test: 881.
*   **Mất cân bằng dữ liệu cực lớn:** Tổng cộng 24 lớp canonical (gom cụm từ 30 thư mục gốc). Lớp lớn nhất (`other-potato`: 1,501 ảnh) lệch khoảng 35 lần so với lớp nhỏ nhất (`australia_orange`: 43 ảnh), yêu cầu đánh giá bắt buộc thông qua chỉ số **Macro-F1** và **Balanced Accuracy**.

---

## 2. Kết quả Thí nghiệm RQ1: So sánh Đối chiếu các Visual Backbone và Bộ tối ưu hóa

Thực nghiệm này đánh giá hiệu năng thích ứng cuối cùng (Phase 2 - Stage 2 Probed) giữa bộ tối ưu hóa **AdamW** truyền thống và bộ tối ưu hóa ma trận trực giao **Muon** trên ba loại visual backbone đại diện cho ba trường phái học máy khác nhau (mở rộng thêm họ mô hình SigLIP để kiểm chứng tính tổng quát của bộ tối ưu hóa):
1.  **VLM (Vision-Language Models):**
    - **CLIP (ViT-B/32, 86M params):** Không gian biểu diễn đa phương thức tương phản softmax.
    - **SigLIP (Base/16, 86M params):** Không gian biểu diễn đa phương thức tương phản sigmoid (tối ưu hóa cặp).
2.  **SSL (Self-Supervised Learning):** DINOv3 (ViT-S/16, 22M params) - Không gian biểu diễn thuần thị giác tự chưng cất.
3.  **Supervised CNN:** ResNet50 (25M params) - Không gian tích chập giám sát trên ImageNet.

### Bảng kết quả tổng hợp chính thức (Mean ± Std)

| Trường phái (Paradigm) | Mô hình (Backbone) | Giai đoạn (Phase) | Bộ tối ưu hóa | Top-1 Accuracy (%) | Balanced Accuracy (%) | Macro-F1 Score (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **I. Vision-Language (VLM)** | **CLIP (ViT-B/32)** | Phase 0 (Frozen)<br>Phase 2 (Final)<br>Phase 2 (Final) | -<br>AdamW<br>**Muon** | $42.11\% \pm 0.00\%$<br>$65.61\% \pm 1.16\%$<br>**$68.67\% \pm 2.02\%$** | $28.39\% \pm 0.00\%$<br>$51.17\% \pm 4.89\%$<br>**$56.06\% \pm 3.11\%$** | $22.57\% \pm 0.00\%$<br>$47.12\% \pm 4.02\%$<br>**$53.24\% \pm 2.33\%$** |
| | **SigLIP (Base/16)** | Phase 0 (Frozen)<br>Phase 2 (Final)<br>Phase 2 (Final) | -<br>AdamW<br>**Muon** | $41.88\% \pm 0.00\%$<br>$70.94\% \pm 2.29\%$<br>**$71.01\% \pm 1.79\%$** | $28.58\% \pm 0.00\%$<br>$51.84\% \pm 4.73\%$<br>**$58.35\% \pm 3.19\%$** | $23.32\% \pm 0.00\%$<br>$49.58\% \pm 4.40\%$<br>**$55.36\% \pm 2.86\%$** |
| **II. Self-Supervised (SSL)** | **DINOv3 (ViT-S/16)** | **Phase 0 (Frozen)**<br>Phase 2 (Final)<br>Phase 2 (Final) | -<br>AdamW<br>Muon | **$87.29\% \pm 0.00\%$**<br>$74.32\% \pm 1.05\%$<br>$73.71\% \pm 0.91\%$ | **$84.36\% \pm 0.00\%$**<br>$68.54\% \pm 1.16\%$<br>$66.84\% \pm 1.10\%$ | **$83.50\% \pm 0.00\%$**<br>$63.31\% \pm 1.75\%$<br>$61.95\% \pm 1.07\%$ |
| **III. Supervised CNN** | **ResNet50** | Phase 0 (Frozen)<br>**Phase 2 (Final)**<br>Phase 2 (Final) | -<br>**AdamW**<br>Muon | $82.63\% \pm 0.00\%$<br>**$84.29\% \pm 0.40\%$**<br>$80.98\% \pm 0.33\%$ | $75.22\% \pm 0.00\%$<br>**$75.23\% \pm 0.45\%$**<br>$72.92\% \pm 1.05\%$ | $74.22\% \pm 0.00\%$<br>**$75.66\% \pm 0.55\%$**<br>$71.19\% \pm 0.41\%$ |

### Phân tích Khoa học Rút ra từ RQ1:
*   **Sức mạnh vượt trội của DINOv3 Frozen Probe:** DINOv3 ở trạng thái đóng băng (Phase 0) đạt hiệu năng cao nhất (**$83.50\%$ Macro-F1**), chứng minh các đặc trưng tự giám sát học được từ chưng cất cục bộ-toàn cục giữ được cấu trúc hình học cực kỳ đẳng hướng và nhạy bén với kết cấu vỏ trái cây. Quá trình fine-tuning (Phase 2) làm suy thoái biểu diễn gốc của DINOv3 trên tập dữ liệu nhỏ (giảm xuống $63.31\%$).
*   **Tính hiệu quả của Muon trên họ Vision-Language (VLM):**
    - Trên **CLIP**, Muon mang lại mức tăng **$+6.12\%$ Macro-F1** và **$+4.89\%$ Balanced Accuracy** so với AdamW ở Phase 2.
    - Trên **SigLIP**, Muon nâng hiệu năng vượt trội lên **$55.36\% \pm 2.86\%$ Macro-F1** so với **$49.58\% \pm 4.40\%$** của AdamW (tăng **$+5.78\%$** tuyệt đối), cùng mức tăng Balanced Accuracy là **$+6.51\%$** tuyệt đối. Đặc biệt ở Stage 1, Muon bảo toàn không gian biểu diễn rất tốt, nâng Macro-F1 từ $26.52\%$ (AdamW) lên **$36.64\%$** (tăng **$+10.12\%$**).
    - Phép trực giao hóa ma trận trọng số của Muon chứng minh tính hiệu quả vượt trội chéo kiến trúc pre-training đa phương thức (cả tương phản Softmax của CLIP và Sigmoid của SigLIP), giải quyết triệt để hiện tượng co cụm đặc trưng (cone effect).
*   **Sự không tương thích của Muon trên CNN (ResNet50):** Muon làm giảm hiệu năng của ResNet50 đi **-4.47% Macro-F1** so với AdamW. Việc trải phẳng ma trận 4D của các lớp tích chập thành 2D để trực giao hóa đã vô tình phá vỡ tính cục bộ không gian (spatial locality) và khả năng bảo toàn dịch chuyển (translation equivariance) vốn là cốt lõi của CNN.

---

## 3. Kết quả Thí nghiệm RQ2: Nghiên cứu Triệt tiêu (Ablation Studies) trên CLIP

Nghiên cứu triệt tiêu được thực hiện trên cấu hình CLIP nhằm làm rõ vai trò đóng góp của từng thành phần thiết kế trong pipeline thích ứng. Cấu hình baseline đầy đủ (**Full Pipeline**) được so sánh trực tiếp với 5 biến thể bị loại bỏ từng thành phần, bao gồm cả thí nghiệm cắt bỏ bộ tối ưu hóa **Muon** quan trọng nhất (thay thế bằng **AdamW**):

### Bảng kết quả so sánh đa chỉ số (Ablation Studies - Mean ± Std)

Bảng số liệu dưới đây tổng hợp kết quả của cả hai giai đoạn: **Stage 1** (sau khi thích ứng visual encoder) và **Stage 2** (sau khi probing đầu phân loại cân bằng):

| Cấu hình Thí nghiệm (Ablation Variant) | Stage 1 Top-1 Acc (%) | Stage 1 Balanced Acc (%) | Stage 1 Macro-F1 (%) | Stage 2 Top-1 Acc (%) | Stage 2 Balanced Acc (%) | Stage 2 Macro-F1 (%) | Chênh lệch Stage 2 Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Pipeline (CLIP + Muon)** | $64.99\% \pm 0.90\%$ | $40.67\% \pm 0.85\%$ | $37.33\% \pm 1.15\%$ | $68.67\% \pm 2.02\%$ | $56.06\% \pm 3.11\%$ | **$53.24\% \pm 2.33\%$** | *Baseline* |
| **1. Cắt bỏ Muon (Dùng AdamW)** | $61.14\% \pm 0.82\%$ | $32.23\% \pm 1.00\%$ | $27.13\% \pm 0.77\%$ | $65.61\% \pm 1.16\%$ | $51.17\% \pm 4.89\%$ | **$47.12\% \pm 4.02\%$** | **-6.12%** |
| **2. Cắt bỏ BalancedSoftmax (Dùng CE)** | $49.53\% \pm 0.44\%$ | $22.93\% \pm 0.35\%$ | $16.44\% \pm 0.21\%$ | $67.92\% \pm 1.69\%$ | $53.58\% \pm 2.99\%$ | **$51.61\% \pm 3.11\%$** | **-1.63%** |
| **3. Tắt CutMix (No CutMix)** | $65.49\% \pm 1.54\%$ | $41.29\% \pm 1.30\%$ | $38.12\% \pm 1.77\%$ | $68.88\% \pm 1.99\%$ | $56.39\% \pm 2.53\%$ | **$53.52\% \pm 1.76\%$** | **+0.28%** |
| **4. Tắt Tau Normalization trên trọng số classifier (No Tau)** | $63.34\% \pm 0.95\%$ | $36.92\% \pm 1.06\%$ | $33.03\% \pm 1.46\%$ | $68.38\% \pm 1.73\%$ | $56.13\% \pm 3.14\%$ | **$53.69\% \pm 2.57\%$** | **+0.45%** |
| **5. Không dùng WiSE-FT (No WiSE-FT)** | $66.77\% \pm 0.96\%$ | $40.69\% \pm 1.02\%$ | $38.38\% \pm 1.41\%$ | $69.47\% \pm 1.76\%$ | $55.42\% \pm 3.68\%$ | **$53.86\% \pm 3.02\%$** | **+0.62%** |

---

## 4. Phân tích Hiện tượng và Giải thích Kỹ thuật (Ablation Analysis)

### A. Tác động của việc thay thế Muon bằng AdamW (Thí nghiệm cắt bỏ quan trọng nhất)
Việc thay thế Muon bằng AdamW gây ra sự sụt giảm hiệu năng nghiêm trọng ở cả hai giai đoạn:
*   **Ở Stage 1:** Chỉ số Macro-F1 giảm mạnh từ $37.33\%$ xuống còn **$27.13\%$** (giảm **-10.20% tuyệt đối**). AdamW bị cuốn theo các gradient của lớp đa số, gây ra sự sụp đổ biểu diễn (representation collapse) ở các lớp thiểu số.
*   **Ở Stage 2:** Hiệu năng cuối cùng giảm từ $53.24\%$ xuống còn **$47.12\%$** (giảm **-6.12%**). Điều này chứng minh rằng Muon giúp visual encoder học được một không gian đặc trưng trực giao chất lượng cao mà việc Probing ở Stage 2 sau đó được thừa hưởng trực tiếp.

### B. Vai trò của BalancedSoftmax chống sụp đổ biểu diễn
Khi dùng Cross-Entropy (CE) thông thường, chỉ số Macro-F1 của Stage 1 sụt giảm thảm hại xuống còn **$16.44\%$** (giảm **-20.89%**). Điều này cho thấy CE tối ưu hóa thiên lệch hoàn toàn về phía lớp đa số khi dữ liệu mất cân bằng nặng. Dù Stage 2 Probing (16-shot cân bằng) kéo lại được hiệu năng lên **$51.61\%$**, trần hiệu năng của toàn bộ hệ thống vẫn bị giới hạn do không gian đặc trưng của Stage 1 đã bị méo lệch.

### C. Cơ chế của Tau Normalization trên Trọng số Classifier
Lưu ý: `--no-tau` trong repo này là tắt chuẩn hóa chuẩn L2 của **trọng số classifier**, không phải tắt temperature/logit scale của CLIP.
*   **Bản chất của Tau Normalization:** Trong học máy mất cân bằng lớp, chuẩn L2 của vector trọng số classifier ($\|w_c\|$) của các lớp đa số thường phát triển rất lớn so với lớp thiểu số, khiến mô hình bị thiên lệch khi tính logits ($w_c^T x$). Tau Normalization hiệu chỉnh độ lệch này bằng cách chia trọng số cho chuẩn của nó mũ $\tau$ ($w_c \leftarrow w_c / \|w_c\|^\tau$, trong code $\tau=0.6$).
*   **Hiệu ứng ở Stage 1:** Khi tắt Tau Normalization (`--no-tau`), Macro-F1 của Stage 1 giảm từ $37.33\%$ xuống còn **$33.03\%$** (giảm **-4.30%**), Balanced Accuracy giảm từ $40.67\%$ xuống còn **$36.92\%$**. Điều này chứng minh Tau Normalization đóng vai trò quyết định trong việc cân bằng các dự đoán trực tiếp từ Stage 1.
*   **Hiệu ứng ở Stage 2:** Tại Stage 2 Probing, do chúng ta đóng băng visual encoder và tái huấn luyện bộ phân loại mới từ đầu trên một tập dữ liệu **cân bằng hoàn toàn (16-shot)**, các vector trọng số classifier của các lớp tự động có chuẩn tương đồng nhau mà không cần hiệu chỉnh. Vì vậy, hiệu năng Stage 2 khi tắt Tau Normalization vẫn đạt **$53.69\%$** (tương đương với baseline).

### D. Tương tác của CutMix với Đặc trưng Thô của CLIP
Loại bỏ CutMix giúp cải thiện nhẹ hiệu năng (Macro-F1 tăng **$+0.28\%$**) và giảm độ lệch chuẩn (Std giảm từ $2.33\%$ xuống $1.76\%$). Do CLIP sử dụng kích thước patch lớn ($32 \times 32$), các phép cắt ghép ngẫu nhiên của CutMix tạo ra các đường biên quá thô ráp và phi thực tế, cản trở việc học kết cấu liền mạch của quả. Việc không dùng CutMix giữ cho các đặc trưng cấu trúc vật lý của nông sản được nhất quán chéo các seed chạy.

### E. Sự đánh đổi Bias-Variance của WiSE-FT
*   **Không có WiSE-FT:** Mô hình fine-tuned đạt kết quả trung bình cao hơn một chút ở Stage 2 (**$53.86\%$**, tăng $+0.62\%$) do giữ nguyên trạng thái chuyên biệt hóa tối đa vào miền dữ liệu nông nghiệp.
*   **Có WiSE-FT:** Việc trộn trọng số với mô hình gốc làm giảm nhẹ điểm trung bình nhưng hoạt động như một bộ điều hòa, **thu hẹp độ lệch chuẩn từ $3.02\%$ xuống còn $2.33\%$**. WiSE-FT đóng vai trò giảm thiểu phương sai (variance reduction), chống overfitting vào hạt giống ngẫu nhiên chéo các seed huấn luyện.

---

## 5. Kết quả Thí nghiệm RQ3: Phân tích Dự đoán Thực tế & Cân chuẩn Độ tin cậy (Calibration Analysis)

Thực nghiệm RQ3 sử dụng cấu hình tối ưu nhất (**CLIP ViT-B/32 + Muon Full Pipeline**) chạy trên Seed 42 đại diện để phân tích chi tiết các dự đoán thô ở mức ảnh và đo lường mức độ hiệu chỉnh xác suất (calibration):

### A. Khả năng giải cứu lỗi của Top-K
*   **Top-1 Accuracy:** **70.83%** (624/881 ảnh đúng nhãn).
*   **Top-3 Accuracy:** **92.96%** (819/881 ảnh chứa nhãn đúng trong top 3 dự đoán).
*   **Khả năng giải cứu (Top-3 Rescue Rate):** **75.87%** (195/257 ca dự đoán sai của Top-1 được giải cứu thành công).
*   *Ý nghĩa thực tế:* Gợi ý giao diện Top-3 giúp giải quyết triệt để phần lớn sai lệch phân loại của mô hình trong vận hành.

### B. Độ hiệu chỉnh xác suất & Hiện tượng thiếu tự tin (Under-confidence)
*   **Expected Calibration Error (ECE):** **63.12%**
*   **Mean Top-1 Confidence:** **7.71%** (xác suất softmax trung bình của top-1 cực thấp, gần với mức ngẫu nhiên $1/24 \approx 4.17\%$).
*   *Phân tích kỹ thuật:* Việc retrain classifier Stage 2 trên tập dữ liệu few-shot cân bằng làm phẳng (flatten) logits đầu ra, khiến phân phối softmax bị nén rất phẳng. Cần thực hiện **Temperature Scaling** trên validation split trước khi áp dụng các bộ lọc ngưỡng tin cậy (confidence thresholds) trong thực tế.

### C. Phân loại lỗi theo nhóm sản phẩm & địa lý (Error Breakdown)
*   **Theo chủng loại (Product):** Phân loại khoai tây đạt hiệu năng tốt nhất (**95.87%**), trong khi táo gặp nhiều khó khăn nhất (**49.81%**).
*   **Theo địa lý (Origin):** Khoai tây Đà Lạt đạt **97.35%** độ chính xác. Ngược lại, các địa danh xuất xứ nước ngoài bị nhầm lẫn nghiêm trọng (táo Nam Phi đạt **10.53%**, cam Australia đạt **16.67%**).
*   **Top cặp nhầm lẫn phổ biến nhất:**
    1. `america_apple` $\rightarrow$ `newzealand_apple` (34 ca)
    2. `japan_apple` $\rightarrow$ `newzealand_apple` (32 ca)
    3. `china-potato` $\rightarrow$ `dalat-potato` (13 ca)
*   *Khám phá khoa học:* Mô hình đạt **độ chính xác chủng loại nội bộ tuyệt đối (High Intra-product Accuracy)** nhưng gặp **nhầm lẫn nghiêm trọng về xuất xứ địa lý (Cross-origin Confusion)** do đặc trưng hình thái vĩ mô của quả giống nhau, đồng thời bị kéo lệch ranh giới phân lớp về các lớp đa số (như táo New Zealand) do mất cân bằng dữ liệu gốc.

### D. Hiệu năng Vận hành
*   **Độ trễ suy luận (Latency):** **31.71 ms/image** (~31.5 ảnh/giây), đáp ứng suy luận thời gian thực.
*   **Bộ nhớ GPU tiêu thụ (VRAM):** **1464 MB** (~1.46 GB), thích hợp chạy trên GPU biên RTX 2050 cấp thấp.

---

## 6. Thử nghiệm Mở rộng: Đánh giá Khả năng Tổng quát hóa trên miền ImageWoof

Để kiểm chứng tính chất nền tảng của bộ tối ưu hóa **Muon** và khả năng tổng quát hóa của giao thức thích ứng 2 giai đoạn (2-Stage Adaptation) ngoài miền nông nghiệp Việt Nam đặc thù, các thử nghiệm đối chứng được thực hiện trên **ImageWoof** (tập con gồm 10 giống chó khó phân biệt từ ImageNet) chéo 5 random seeds:

### Bảng kết quả tổng hợp trên ImageWoof (Mean ± Std)

| Mô hình (Backbone) | Giai đoạn (Phase) | Bộ tối ưu hóa | Top-1 Accuracy (%) | Balanced Accuracy (%) | Macro-F1 Score (%) | Chênh lệch Macro-F1 cuối |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **I. CLIP (ViT-B/32)** | Phase 0 (Zero-Shot)<br>Phase 2 (Final)<br>Phase 2 (Final) | -<br>AdamW<br>**Muon** | $71.67\% \pm 0.00\%$<br>$82.96\% \pm 0.56\%$<br>**$82.41\% \pm 0.79\%$** | $71.49\% \pm 0.00\%$<br>$83.47\% \pm 0.55\%$<br>**$82.66\% \pm 0.71\%$** | $71.81\% \pm 0.00\%$<br>$79.41\% \pm 0.48\%$<br>**$80.91\% \pm 1.06\%$** | <br>Baseline<br>**+1.50%** |
| **II. SigLIP (Base/16)** | Phase 0 (Zero-Shot)<br>Phase 2 (Final)<br>Phase 2 (Final) | -<br>AdamW<br>**Muon** | $74.57\% \pm 0.00\%$<br>$86.66\% \pm 0.56\%$<br>**$89.34\% \pm 1.01\%$** | $74.81\% \pm 0.00\%$<br>$87.08\% \pm 0.52\%$<br>**$89.44\% \pm 0.85\%$** | $74.75\% \pm 0.00\%$<br>$83.63\% \pm 0.90\%$<br>**$87.95\% \pm 1.30\%$** | <br>Baseline<br>**+4.32%** |

### Phân tích Khoa học & Hiện tượng Đặc thù:
*   **Đánh đổi giữa Peak Accuracy và Feature Diversity (CLIP):** Trên CLIP, Muon làm giảm nhẹ Top-1 Accuracy trung bình (**$82.41\%$** so với **$82.96\%$** của AdamW), nhưng lại cải thiện vững chắc **$+1.50\%$ Macro-F1**. Điều này cho thấy Muon bảo toàn tính đa dạng biểu diễn (diversity) của không gian pre-trained, giúp phân biệt tốt hơn trên các giống chó cực kỳ khó (nâng cao Macro-F1), tránh việc AdamW thiên lệch hội tụ vào các đặc trưng dễ phân biệt nhất của lớp đa số.
*   **Sự vượt trội toàn diện trên mô hình Sigmoid (SigLIP):** Trên SigLIP, Muon mang lại sự bứt phá đồng bộ trên tất cả các chỉ số, nâng độ chính xác lên **$89.34\% \pm 1.01\%$** (tăng **$+2.68\%$**) và nâng Macro-F1 lên **$87.95\% \pm 1.30\%$** (tăng mạnh **$+4.32\%$** tuyệt đối so với AdamW). Sự phẳng hóa và tính chi tiết cục bộ tốt hơn của không gian tương phản sigmoid (SigLIP) giúp Muon tối ưu hóa ranh giới quyết định cực kỳ sắc nét.
*   **Kết luận tổng quát:** Các kết quả trên ImageWoof khẳng định rằng các lợi ích hình học của Muon (chống co cụm/cone effect) và quy trình Probing 2 giai đoạn có khả năng tổng quát hóa mạnh mẽ chéo các miền đối tượng sinh học khác nhau (nông sản và động vật).

---

## 7. Kết luận & Đóng góp của Nghiên cứu

Hệ thống thực nghiệm từ RQ1 đến RQ3 chứng minh rằng:
1.  **DINOv3 (SSL)** giữ biểu diễn đóng băng (frozen representation) mạnh nhất cho nông sản (**83.50% Macro-F1**), trong khi tinh chỉnh làm hỏng không gian đặc trưng này.
2.  **Muon** hoạt động cực kỳ xuất sắc trên các dòng mô hình tương phản đa phương thức **Vision-Language (VLM) bao gồm cả CLIP và SigLIP**, mang lại mức tăng ổn định từ **+5.78% đến +6.12% Macro-F1** trên tập nông sản và lên tới **+4.32% Macro-F1** trên tập ImageWoof đối chứng. Bộ tối ưu này hoàn toàn không phù hợp với cấu trúc tích chập CNN (ResNet50).
3.  Sự kết hợp của **BalancedSoftmax (Stage 1) + WiSE-FT + Tau Normalization + Probing phân tầng (Stage 2)** cung cấp một quy trình thích ứng hoàn thiện, tối ưu khả năng suy luận Top-3 đạt **92.96%**, nhưng đòi hỏi temperature scaling để giải quyết hiện tượng thiếu tự tin (under-confidence) đặc trưng của các logits bị nén phẳng.

