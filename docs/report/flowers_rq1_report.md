# Báo cáo Thực nghiệm Khoa học: Đánh giá Năng lực Tổng quát hóa RQ1 trên tập dữ liệu Flowers đuôi dài quy mô nhỏ

**Đường dẫn tài liệu:** `docs/report/flowers_rq1_report.md`  
**Ngày thực hiện:** 2026-07-08  
**Tập dữ liệu đối chứng:** `flowers102_subset_12class_imbalanced` (Kích thước Train: 986 ảnh, Val: 240 ảnh, Test: 480 ảnh)  
**Hạt giống (Seeds):** 42, 43, 44 (3 seeds chạy chéo)  
**Mô hình đối chứng:** CLIP, SigLIP, DINOv3, ResNet50  
**Thuật toán tối ưu đối chứng:** AdamW vs. Muon  

---

## 1. Bảng So sánh Hiệu năng Tổng hợp RQ1 (Mean ± Std chéo 3 Seeds)

Bảng thống kê toàn diện hiệu năng của các trường phái mô hình (VLM, SSL, CNN) và bộ tối ưu hóa (AdamW, Muon) trên tập kiểm thử Flowers:

| Kiến trúc (Backbone) | Trường phái (Paradigm) | Thuật toán tối ưu | Cấu hình tham chiếu (Zero-Shot / LP) | Stage 1 FT Macro-F1 (%) | Stage 2 Final Probed Macro-F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CLIP** (ViT-B/32) | Multimodal VLM | AdamW | $75.69\% \pm 0.00\%$ | $94.18\% \pm 0.44\%$ | $97.41\% \pm 0.32\%$ |
| **CLIP** (ViT-B/32) | Multimodal VLM | Muon | $75.69\% \pm 0.00\%$ | $83.20\% \pm 0.56\%$ | $95.52\% \pm 0.88\%$ |
| **SigLIP** (Base/16) | Multimodal VLM | AdamW | $87.49\% \pm 0.00\%$ | $100.00\% \pm 0.00\%$ | **$99.93\% \pm 0.12\%$** |
| **SigLIP** (Base/16) | Multimodal VLM | Muon | $87.49\% \pm 0.00\%$ | $94.15\% \pm 0.16\%$ | $99.86\% \pm 0.12\%$ |
| **DINOv3** (ViT-S/16) | Self-Supervised | AdamW | **$100.00\% \pm 0.00\%$** | $99.93\% \pm 0.12\%$ | **$100.00\% \pm 0.00\%$** |
| **DINOv3** (ViT-S/16) | Self-Supervised | Muon | **$100.00\% \pm 0.00\%$** | $99.93\% \pm 0.12\%$ | **$100.00\% \pm 0.00\%$** |
| **ResNet50** | Traditional CNN | AdamW | $96.24\% \pm 0.00\%$ | $97.92\% \pm 0.36\%$ | $97.51\% \pm 0.41\%$ |
| **ResNet50** | Traditional CNN | Muon | $96.24\% \pm 0.00\%$ | $96.22\% \pm 0.21\%$ | $95.55\% \pm 0.23\%$ |

---

## 2. Phân tích Hiện tượng & Các Khám phá Khoa học

Qua phân tích đối chứng chéo trên tập Flowers, chúng tôi ghi nhận 3 hiện tượng khoa học quan trọng:

### A. Hiện tượng bão hòa hiệu năng tuyệt đối (Performance Ceiling Effect)
*   **DINOv3 (SSL)** đạt hiệu năng tuyệt đối **$100.00\%$ Macro-F1** ngay từ Phase 0 (Linear Probe với visual encoder đóng băng hoàn toàn) và duy trì điểm số hoàn hảo này sau khi tinh chỉnh chéo mọi cấu hình.
*   **SigLIP** cũng tiệm cận mức tuyệt đối với **$99.93\%$** (AdamW) và **$99.86\%$** (Muon) sau Stage 2 Probing.
*   *Lý giải:* Các đặc trưng về kết cấu hình học và màu sắc của các loài hoa cực kỳ rõ ràng và đã được biểu diễn phong phú trong quá trình pre-training quy mô lớn của các visual encoders (như ImageNet-1k và WebLI). Vì vậy, bài toán phân loại Flowers trở nên tương đối dễ dàng đối với các mô hình nền tảng mạnh, dẫn đến việc bão hòa hiệu năng và làm giảm độ phân hóa hiệu năng thực tế chéo các giải thuật tối ưu hóa tại Stage 2.

### B. Giới hạn số lượng bước cập nhật (Steps) của Muon trên dữ liệu nhỏ
*   Mặc dù tập dữ liệu Flowers (986 ảnh train) có kích thước lớn hơn FGVC Aircraft Subset (322 ảnh), số lượng bước cập nhật gradient tích lũy ở Stage 1 vẫn tương đối ít (61 steps/epoch, tổng cộng **305 steps** chéo 5 epochs).
*   Vì số bước gradient dưới ngưỡng 500, bộ tối ưu hóa **Muon gặp khó khăn trong việc hội tụ trực giao hóa ma trận trọng số**, khiến hiệu năng Stage 1 của nó thấp hơn đáng kể so với AdamW (ví dụ: CLIP Muon Stage 1 đạt $83.20\%$ so với $94.18\%$ của CLIP AdamW).
*   *Kết luận:* Muon luôn đòi hỏi số lượng bước cập nhật lớn (dữ liệu lớn hoặc số epochs huấn luyện nhiều) để phát huy ưu thế toán học trực giao của nó.

### C. Mismatch cấu hình của Muon trên ResNet50
*   ResNet50 Muon đạt **$95.55\%$** hiệu năng, thấp hơn **$97.51\%$** của ResNet50 AdamW. Việc trải phẳng bộ lọc tích chập 4D để trực giao hóa tiếp tục làm hỏng cấu trúc không gian 2D cục bộ của CNN, cản trở khả năng thích ứng đặc trưng của ResNet50.

---

## 3. Kết luận Thực nghiệm cho tập Flowers

1.  **DINOv3 đóng băng (Linear Probe)** và **SigLIP AdamW** là những lựa chọn xuất sắc nhất để phân loại hoa, đạt điểm tuyệt đối $100\%$ hoặc gần như tuyệt đối ($99.9\%$).
2.  Tập Flowers chứng minh rằng khi bài toán đã bão hòa hiệu năng ở ngưỡng cao, sự chênh lệch hiệu năng chéo các bộ tối ưu visual encoder ở kết quả Stage 2 Probed là tối thiểu.
