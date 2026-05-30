# Quy Cách Nghiên Cứu Thực Nghiệm: Thích Ứng Mô Hình Nền Tảng Theo Giai Đoạn Cho Nhận Dạng Nông Sản Cấp Thư Mục

Tài liệu này xác lập quy cách nghiên cứu thực nghiệm, định nghĩa khoa học, phương pháp luận và lộ trình triển khai chi tiết cho đề tài nhận dạng nông sản cấp thư mục trên tập dữ liệu cục bộ `data/tlu-states`.

---

## 1. Định Nghĩa Bài Toán & Thách Thức Dữ Liệu (Source Context)

Nhiệm vụ cốt lõi của nghiên cứu là **Nhận dạng nông sản cấp thư mục có giám sát (Supervised Folder-Level Agricultural Recognition)**. Mỗi thư mục con nằm trong `data/tlu-states/images` được coi là một lớp độc lập, tạo thành bài toán phân loại **30 lớp**.

### Thách thức chính của miền dữ liệu nông sản cục bộ:
1.  **Sự giống nhau cực độ giữa các lớp (Fine-Grained Similarity):** Các loại quả cùng chủng loại nhưng khác xuất xứ địa lý (ví dụ: táo Mỹ, táo Nhật, táo Việt Nam) có đặc trưng thị giác bên ngoài cực kỳ tương đồng.
2.  **Mất cân bằng dữ liệu cực đại (Severe Long-Tailed Distribution):** Lớp lớn nhất (`other-potato`: 1,501 ảnh) lệch gấp **34.9 lần** so với lớp nhỏ nhất (`australia_orange`: 43 ảnh). Điều này dễ khiến mô hình bị thiên lệch (bias) về phía các lớp đa số.
3.  **Hiện tượng nhập nhằng ngữ nghĩa (Semantic Collision):** Tồn tại các thư mục song song có ý nghĩa trùng lặp như `china_*` vs `chinese_*`, và `vietnam_*` vs `vietnamese_*`.
4.  **Sự đa dạng định dạng và bối cảnh nhiễu:** Dữ liệu chứa ảnh định dạng `.heic` bên cạnh các ảnh thông thường, ảnh chụp chứa nhiều yếu tố nhiễu nền như tay người cầm, bao bì nhựa, rổ đựng, và kệ hàng siêu thị.

---

## 2. Câu Hỏi Nghiên Cứu (Research Questions - RQs)

Để nghiên cứu đạt chuẩn khoa học nghiêm túc, toàn bộ thiết kế thực nghiệm được xây dựng để trả lời 3 câu hỏi nghiên cứu cốt lõi sau:

### ❓ RQ1. So Sánh Các Trường Phái Mô Hình (Model Paradigm Comparison)
*Hiệu năng của các mô hình nền tảng thích ứng (CLIP-first, DINOv3, và mô hình lai Hybrid CLIP+DINOv3) vượt trội như thế nào so với các phương pháp phân loại hình ảnh CNN truyền thống (ResNet50) khi cùng áp dụng quy trình thích ứng nhiều giai đoạn trên tập dữ liệu nông sản mất cân bằng?*

### ❓ RQ2. Nghiên Cứu Cắt Bỏ Thành Phần (Ablation Study)
*Mức độ đóng góp toán học cụ thể của từng thành phần thiết kế trong mô hình đề xuất (bao gồm: Giai đoạn 2 Probing, tăng cường ảnh CutMix, và bộ tối ưu hóa Muon) đối với hiệu năng phân loại tổng thể là gì?*

### ❓ RQ3. Đánh Giá Suy Luận Thực Tế (Practical Prediction)
*Mô hình đề xuất cuối cùng có khả năng đưa ra dự đoán đáng tin cậy, tối ưu về mặt tốc độ (độ trễ suy luận) và tài nguyên phần cứng dưới các điều kiện thực tế (ánh sáng phức tạp, đối tượng bị che khuất) hay không?*

---

## 3. Ma Trận 5 Thực Nghiệm Cốt Lõi (Core Experiment Matrix)

Chúng tôi thiết lập ma trận 5 thực nghiệm phân tách rõ ràng để đối chứng chéo giữa 3 trường phái biểu diễn thị giác (CNN vs Multimodal ViT vs Self-Supervised ViT) và 2 thuật toán tối ưu (AdamW vs Muon) dưới cùng một quy trình thích ứng 2 giai đoạn:

| Mã số thực nghiệm | Trường phái biểu diễn thị giác | Kiến trúc backbone | Thuật toán tối ưu | Quy trình thích ứng | Trạng thái thực nghiệm |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **EXP-1** | Traditional Supervised CNN | ResNet50 | AdamW | 2-Stage | Baseline CNN đối chứng cổ điển |
| **EXP-2** | Multimodal Contrastive ViT | CLIP (ViT-B/32) | AdamW | 2-Stage | Baseline VLM đối chứng (Đã hoàn thành: **63.05%**) |
| **EXP-3** | Multimodal Contrastive ViT | CLIP (ViT-B/32) | Muon | 2-Stage | Thực nghiệm đánh giá riêng lẻ optimizer Muon |
| **EXP-4** | Self-Supervised ViT | DINOv3 | AdamW | 2-Stage | Thực nghiệm đánh giá riêng lẻ backbone DINOv3 |
| **EXP-5** | Self-Supervised ViT | DINOv3 | Muon | 2-Stage | **Cấu hình đề xuất tối ưu nhất (Proposed Champion)** |

---

## 4. Phương Pháp Luận: Quy Trình Thích Ứng 2 Giai Đoạn (Stage-Wise Adaptation)

Phương pháp đề xuất loại bỏ hoàn toàn cơ chế truy hồi ảnh LAION bên ngoài của SWAT, thay thế bằng quy trình thích ứng có giám sát trực tiếp trên miền dữ liệu nông sản cục bộ theo các bước sau:

### Giai Đoạn 0: Khởi Tạo Trọng Số Bộ Phân Loại (Cosine Similarity Initialization)
*   *Áp dụng đối với CLIP:* Sử dụng Text Tower đóng băng của CLIP để trích xuất đặc trưng văn bản từ câu prompt tiêu chuẩn: `"a photo of agricultural product [label_clean]"`. Các vector này được chuẩn hóa $L_2$ và dùng để khởi tạo trọng số cho classifier head tuyến tính không có bias.
*   *Áp dụng đối với DINOv3 và ResNet50:* Khởi tạo classifier head tuyến tính ngẫu nhiên (không dùng văn bản phụ thuộc).

### Giai Đoạn 1: Thích Ứng Đặc Trưng Miền Nông Sản (Stage 1 Feature Adaptation)
*   **Mục tiêu:** Mở khóa visual backbone để tinh chỉnh nhẹ không gian đặc trưng thích ứng với nông sản miền nhiệt đới.
*   **Dữ liệu sử dụng:** Huấn luyện trên **toàn bộ 70% tập dữ liệu Train (~4,425 ảnh)**.
*   **Kỹ thuật chống mất cân bằng:** Sử dụng hàm loss **Balanced Softmax Loss**, hiệu chỉnh trực tiếp xác suất logits đầu ra dựa trên tần suất mẫu của các lớp trong tập huấn luyện (`cls_num_list`), giúp bảo vệ các lớp thiểu số khỏi bị áp đảo.
*   **Kỹ thuật chống quá khớp (Overfitting):** Áp dụng **CutMix Augmentation** với xác suất 0.5. Cắt một mảnh hình chữ nhật ngẫu nhiên từ Ảnh B dán đè lên Ảnh A, trộn nhãn tương ứng theo tỷ lệ diện tích thực tế:
    $$\text{Target}_{\text{mixed}} = \lambda_{\text{actual}} \cdot \text{Target}_A + (1 - \lambda_{\text{actual}}) \cdot \text{Target}_B$$
*   **Hậu xử lý thích ứng:**
    *   **WiSE-FT (Weight Ensembling):** Nội suy tuyến tính trọng số mô hình gốc ($\theta_0$) và mô hình tinh chỉnh ($\theta_1$) với hệ số $\alpha = 0.5$ để tránh quên lãng thảm họa:
        $$\theta_{\text{final}} = (1 - \alpha)\theta_0 + \alpha\theta_1$$
    *   **Tau Normalization:** Chuẩn hóa các hàng trọng số của Classifier Head bằng chuẩn $L_2$ mũ $\tau$ ($\tau = 0.6$) để thu hẹp khoảng cách logits.

### Giai Đoạn 2: Hiệu Chỉnh Ranh Giới Quyết Định Cân Bằng (Stage 2 Balanced Probing)
*   **Mục tiêu:** Định hình lại Classifier Head, triệt tiêu hoàn toàn sự thiên vị (bias) đối với các lớp đa số.
*   **Thiết lập:** **Đóng băng hoàn toàn** visual encoder đã được thích ứng từ Giai đoạn 1.
*   **Dữ liệu sử dụng:** Trích xuất ngẫu nhiên cố định **16-shot (16 ảnh) cho mỗi lớp** từ tập Train gốc để tạo thành một tập huấn luyện few-shot cân bằng hoàn hảo (16 * 30 = 480 ảnh).
*   **Huấn luyện:** Chỉ huấn luyện duy nhất Classifier Head tuyến tính trong `10 epochs` với learning rate lớn (`1e-3`), sử dụng hàm loss CrossEntropy tiêu chuẩn.
*   **Bộ tối ưu hóa Muon:** Ở cấu hình đề xuất (EXP-5), thuật toán tối ưu **Muon** được áp dụng riêng cho các ma trận trọng số ẩn 2D của visual encoder tại Stage 1 (thay thế cho AdamW), giúp mô hình cập nhật trực giao hóa nhanh chóng và học các đặc trưng tinh tế nhất.

---

## 5. Thiết Kế Nghiên Cứu Cắt Bỏ & Đánh Giá Thực Tế (RQ2 & RQ3)

### 🔬 Kế Hoạch Nghiên Cứu Cắt Bỏ (Ablation Study - RQ2)
Để chứng minh giá trị của từng khối thành phần trên cấu hình đề xuất tốt nhất (DINOv3 + Muon + 2-Stage), chúng tôi thiết lập 4 bài thử nghiệm cắt bỏ:
1.  **Cắt bỏ Muon (W/O Muon):** Chuyển bộ tối ưu hóa visual backbone tại Stage 1 về AdamW tiêu chuẩn.
2.  **Cắt bỏ Giai đoạn 2 (W/O Stage 2):** Đánh giá trực tiếp mô hình sau Stage 1 trên tập Test độc lập, bỏ qua bước balanced few-shot probing.
3.  **Cắt bỏ CutMix (W/O CutMix):** Huấn luyện Stage 1 trên ảnh gốc không áp dụng CutMix.
4.  **Cắt bỏ WiSE-FT và Tau Normalization (W/O Post-processing):** Thiết lập $\alpha = 1.0$ và $\tau = 0.0$ ở cuối Stage 1.

### 👁️ Kế Hoạch Đánh Giá Thực Tế & Chẩn Đoán Lỗi (RQ3)
Khả năng dự đoán thực tế được kiểm chứng độc lập trên tập **Test Hold-out (950 ảnh)** qua các tiêu chí trực quan:
1.  **Phân tích lỗi chất lượng (Failure Case Visual Diagnostic):** Trích xuất tự động các ảnh đoán sai trong tập test, phân tích đặc trưng thị giác bị lỗi dưới tác động của các yếu tố ngoại cảnh (che khuất, ánh sáng yếu, sản phẩm tương đồng trực quan).
2.  **Đo lường độ trễ và phần cứng (Latency & VRAM Profiling):** Ghi nhận chính xác số miligiây xử lý trên mỗi bức ảnh (Inference latency - ms/image) và dung lượng VRAM tiêu thụ của từng kiến trúc để đảm bảo tính thực tiễn khi triển khai thời gian thực.
3.  **Trực quan hóa Top-3 Dự đoán (Qualitative Prediction Demo):** Vẽ biểu đồ cột xác suất dự đoán Top-3 kèm hình ảnh minh họa thực tế cho một số mẫu đại diện trong tập kiểm thử.
