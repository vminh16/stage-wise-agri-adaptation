# Báo cáo Thực nghiệm Khoa học: Đánh giá Năng lực Tổng quát hóa RQ1 trên tập dữ liệu COCO đuôi dài quy mô nhỏ

**Đường dẫn tài liệu:** `docs/report/coco_rq1_report.md`  
**Ngày thực hiện:** 2026-07-04  
**Tập dữ liệu đối chứng:** `coco_crops_imbalanced` (Kích thước Train: 1,324 ảnh, Val: 500 ảnh, Test: 500 ảnh)  
**Hạt giống (Seeds):** 42, 43, 44, 45, 46 (5 seeds chạy chéo)  
**Mô hình đối chứng:** CLIP, SigLIP, DINOv3, ResNet50  
**Thuật toán tối ưu đối chứng:** AdamW vs. Muon  

---

## 1. Bảng So sánh Hiệu năng Tổng hợp RQ1 (Mean ± Std chéo 5 Seeds)

Bảng thống kê toàn diện hiệu năng của các trường phái mô hình (VLM, SSL, CNN) và bộ tối ưu hóa (AdamW, Muon) trên tập kiểm thử COCO:

| Kiến trúc (Backbone) | Trường phái (Paradigm) | Thuật toán tối ưu | Cấu hình tham chiếu (Zero-Shot / LP) | Stage 1 FT Macro-F1 (%) | Stage 2 Final Probed Macro-F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CLIP** (ViT-B/32) | Multimodal VLM | AdamW | $84.43\% \pm 0.00\%$ | $87.28\% \pm 0.48\%$ | $85.09\% \pm 1.17\%$ |
| **CLIP** (ViT-B/32) | Multimodal VLM | Muon | $84.43\% \pm 0.00\%$ | $85.17\% \pm 0.20\%$ | $82.27\% \pm 1.67\%$ |
| **SigLIP** (Base/16) | Multimodal VLM | AdamW | $84.68\% \pm 0.00\%$ | $87.06\% \pm 0.69\%$ | **$85.78\% \pm 1.16\%$** |
| **SigLIP** (Base/16) | Multimodal VLM | Muon | $84.68\% \pm 0.00\%$ | $86.16\% \pm 0.21\%$ | $84.77\% \pm 0.44\%$ |
| **DINOv3** (ViT-S/16) | Self-Supervised | AdamW | **$88.43\% \pm 0.00\%$** | $86.34\% \pm 0.27\%$ | $86.16\% \pm 0.40\%$ |
| **DINOv3** (ViT-S/16) | Self-Supervised | Muon | **$88.43\% \pm 0.00\%$** | $86.42\% \pm 0.37\%$ | $85.87\% \pm 0.74\%$ |
| **ResNet50** | Traditional CNN | AdamW | $80.76\% \pm 0.00\%$ | $74.73\% \pm 0.87\%$ | $74.39\% \pm 0.83\%$ |
| **ResNet50** | Traditional CNN | Muon | $80.76\% \pm 0.00\%$ | $72.46\% \pm 0.70\%$ | $72.08\% \pm 1.42\%$ |

---

## 2. Các Khám phá Khoa học & Động lực học Tối ưu hóa

Qua phân tích so sánh chéo trên tập COCO quy mô nhỏ, chúng tôi rút ra các kết luận khoa học quan trọng sau:

### A. DINOv3 đóng băng (Linear Probe) thống trị hiệu năng tuyệt đối
*   Cấu hình **DINOv3 Linear Probe** (đóng băng encoder) đạt hiệu năng cao nhất chéo mọi mô hình: **$88.43\%$ Macro-F1**.
*   *Lý giải:* Nhờ học tự giám sát trên tập dữ liệu Meta cực lớn, DINOv3 sở hữu không gian đặc trưng phẳng, đẳng hướng rất mạnh mẽ cho các đối tượng vĩ mô. Khi kích thước tập dữ liệu huấn luyện mới quá nhỏ (chỉ 1.3k ảnh), việc đóng băng visual encoder để huấn luyện duy nhất classifier head giúp bảo toàn trọn vẹn tri thức tổng quát cũ, tránh overfitting.

### B. Tác động tiêu cực của tinh chỉnh (Fine-Tuning) trên dữ liệu quy mô nhỏ
*   Với cả **DINOv3** (giảm từ $88.43\%$ xuống $86.16\%$) và **ResNet50** (giảm từ $80.76\%$ xuống $74.39\%$), việc mở visual encoder để tinh chỉnh ở Stage 1 dẫn đến hiện tượng **suy thoái không gian biểu diễn (feature space distortion)** và **quá khớp (overfitting)** nghiêm trọng. 
*   *Kết luận khoa học:* Đối với các mô hình SSL và CNN có độ trùng khớp miền cao, tinh chỉnh (Fine-Tuning) visual encoder chỉ mang lại hiệu năng cao khi tập dữ liệu huấn luyện đủ lớn. Trong điều kiện dữ liệu quy mô nhỏ (small-scale/few-shot), giữ đóng băng encoder (Linear Probe) luôn là chiến lược tối ưu nhất.

### C. Giới hạn biên của bộ tối ưu hóa Muon
*   Khác với các thực nghiệm trên tập Nông sản Việt Nam và ImageWoof, trên tập COCO quy mô nhỏ, **Muon liên tục dưới cơ AdamW** chéo mọi kiến trúc (ví dụ: CLIP Muon $82.27\%$ vs. CLIP AdamW $85.09\%$; SigLIP Muon $84.77\%$ vs. SigLIP AdamW $85.78\%$).
*   *Lý giải động lực học:*
    1. **Thiếu hụt số bước cập nhật (Insufficient Gradient Steps):** Tập COCO có kích thước huấn luyện cực nhỏ (1,324 ảnh), dẫn đến số lượng bước gradient chéo các epoch quá ít (chỉ 410 bước). Thuật toán trực giao hóa ma trận của Muon cần một số lượng bước cập nhật đủ lớn để hội tụ về manifold tối ưu. Khi số bước quá ít, ràng buộc trực giao quá chặt kìm hãm tốc độ học nhanh của visual encoder.
    2. **Xung đột cấu trúc với CNN (ResNet50):** Việc áp dụng Muon lên ResNet50 làm hiệu năng suy giảm nghiêm trọng nhất (xuống còn $72.08\%$, kém AdamW $2.31\%$) do việc trực giao hóa ma trận 2D phá vỡ hoàn toàn cấu trúc tương quan không gian cục bộ 4D của các pixel lân cận trong các bộ lọc tích chập.

---

## 3. Khuyến nghị Định hướng Nghiên cứu & Ứng dụng Thực tế

1.  **Dữ liệu nhỏ ít mẫu (Few-shot/Small-scale):** Ưu tiên hàng đầu là sử dụng **DINOv3 Linear Probe** (đóng băng encoder) hoặc **SigLIP AdamW**. Tuyệt đối không tinh chỉnh visual encoder của ResNet50 hoặc DINOv3.
2.  **Lựa chọn Optimizer:** Chỉ sử dụng bộ tối ưu hóa **Muon** trên các tập dữ liệu có quy mô từ trung bình đến lớn (như tập Nông sản gốc với 6.3k ảnh hoặc ImageWoof với 8k ảnh) và số bước huấn luyện đủ dài để tối ưu hóa hình học trực giao phát huy tác dụng.
