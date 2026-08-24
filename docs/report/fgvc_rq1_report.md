# Báo cáo Thực nghiệm Khoa học: Đánh giá Năng lực Tổng quát hóa RQ1 trên tập dữ liệu FGVC Aircraft đuôi dài quy mô siêu nhỏ

**Đường dẫn tài liệu:** `docs/report/fgvc_rq1_report.md`  
**Ngày thực hiện:** 2026-07-07  
**Tập dữ liệu đối chứng:** `fgvc_aircraft_subset_10class_imbalanced` (Kích thước Train: 322 ảnh, Val: 150 ảnh, Test: 333 ảnh)  
**Hạt giống (Seeds):** 42, 43, 44, 45, 46 (5 seeds chạy chéo)  
**Mô hình đối chứng:** CLIP, SigLIP, DINOv3, ResNet50  
**Thuật toán tối ưu đối chứng:** AdamW vs. Muon  

---

## 1. Bảng So sánh Hiệu năng Tổng hợp RQ1 (Mean ± Std chéo 5 Seeds)

Bảng thống kê toàn diện hiệu năng của các trường phái mô hình (VLM, SSL, CNN) và bộ tối ưu hóa (AdamW, Muon) trên tập kiểm thử FGVC Aircraft:

| Kiến trúc (Backbone) | Trường phái (Paradigm) | Thuật toán tối ưu | Cấu hình tham chiếu (Zero-Shot / LP) | Stage 1 FT Macro-F1 (%) | Stage 2 Final Probed Macro-F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CLIP** (ViT-B/32) | Multimodal VLM | AdamW | $53.05\% \pm 0.00\%$ | $61.20\% \pm 1.30\%$ | $60.24\% \pm 1.41\%$ |
| **CLIP** (ViT-B/32) | Multimodal VLM | Muon | $53.05\% \pm 0.00\%$ | $56.75\% \pm 0.75\%$ | $54.70\% \pm 1.64\%$ |
| **SigLIP** (Base/16) | Multimodal VLM | AdamW | $76.35\% \pm 0.00\%$ | $77.14\% \pm 0.38\%$ | $78.67\% \pm 1.02\%$ |
| **SigLIP** (Base/16) | Multimodal VLM | Muon | $76.35\% \pm 0.00\%$ | $77.18\% \pm 0.94\%$ | **$78.72\% \pm 1.89\%$** |
| **DINOv3** (ViT-S/16) | Self-Supervised | AdamW | **$76.23\% \pm 0.00\%$** | $33.51\% \pm 2.94\%$ | $46.09\% \pm 2.06\%$ |
| **DINOv3** (ViT-S/16) | Self-Supervised | Muon | **$76.23\% \pm 0.00\%$** | $32.60\% \pm 2.91\%$ | $45.22\% \pm 2.10\%$ |
| **ResNet50** | Traditional CNN | AdamW | $47.04\% \pm 0.00\%$ | $46.34\% \pm 1.45\%$ | $46.67\% \pm 1.35\%$ |
| **ResNet50** | Traditional CNN | Muon | $47.04\% \pm 0.00\%$ | $38.95\% \pm 1.16\%$ | $43.00\% \pm 1.12\%$ |

---

## 2. Các Khám phá Khoa học & Động lực học Tối ưu hóa

Qua phân tích đối chứng chéo trên tập FGVC Aircraft quy mô siêu nhỏ, chúng tôi rút ra 4 khám phá khoa học mang tính bản lề:

### A. Sự thống trị tuyệt đối của SigLIP trong phân loại chi tiết (Fine-grained)
*   **SigLIP** chứng minh sức mạnh áp đảo so với **CLIP** chéo mọi cấu hình: Zero-shot đạt tới **$76.35\%$ Macro-F1** (so với chỉ **$53.05\%$** của CLIP, lệch **$+23.30\%$**); và hiệu năng cuối đạt **$78.72\%$** (so với **$60.24\%$** của CLIP).
*   *Lý giải cơ chế:* 
    1. **Tổn thất Sigmoid:** Hàm loss sigmoid độc lập cho từng cặp ảnh-văn bản của SigLIP triệt tiêu sự cạnh tranh nhãn gay gắt chéo các giống máy bay cực kỳ tương đồng hình thái, giúp định hình không gian vector phẳng và tách biệt tốt hơn.
    2. **Kích thước Patch không gian:** SigLIP dùng ViT-B/16 (kích thước patch 16x16) lưu giữ các chi tiết tần số cao cục bộ (cánh lái, cửa sổ) tốt hơn gấp nhiều lần so với patch 32x32 của CLIP ViT-B/32.

### B. Sự sụp đổ thảm họa của DINOv3 khi tinh chỉnh (Representation Collapse)
*   Một hiện tượng sụp đổ hiệu năng kinh điển: **DINOv3 Linear Probe đạt tới $76.23\%$ Macro-F1**. Nhưng khi tinh chỉnh visual encoder ở Stage 1, hiệu năng bị sập về **$33.51\%$** và chỉ phục hồi về **$46.09\%$** ở Stage 2 (suy giảm tới **$-30.14\%$ tuyệt đối**).
*   *Lý giải khoa học:* Với tập huấn luyện siêu nhỏ (chỉ 322 ảnh), việc mở khóa visual encoder ViT (22 triệu tham số) gây quá khớp (overfitting) cực đoan vào các chi tiết nhiễu nền của ảnh ít mẫu, phá hủy hoàn toàn không gian trích xuất đặc trưng đẳng hướng học được từ quá trình tự giám sát (SSL).

### C. Giới hạn vật lý của bộ tối ưu Muon trên dữ liệu siêu nhỏ (Few-shot Regime)
*   Khác biệt hoàn toàn với tập Nông sản Việt Nam và ImageWoof, trên FGVC Aircraft, **Muon liên tục thua kém AdamW** ở các mô hình CLIP ($-5.54\%$) và ResNet50 ($-3.67\%$).
*   *Lý giải khoa học:* Tập train chỉ có 322 ảnh dẫn đến mỗi epoch chỉ có 20 bước gradient. Toàn bộ Stage 1 chỉ chạy 100 bước tối ưu. Thuật toán tối ưu trực giao của Muon yêu cầu số lượng bước gradient đủ lớn để thực hiện Newton-Schulz và định hướng ma trận momentum trên manifold trực giao. Khi số bước quá ít (< 500 bước), ràng buộc trực giao kìm hãm hoàn toàn visual encoder thích ứng, khiến AdamW cập nhật tọa độ tự do nhanh chóng đạt hiệu quả cao hơn.

### D. ResNet50 bất lực chéo các lớp máy bay
*   ResNet50 chỉ đạt quanh mức $43\% - 47\%$ Macro-F1. Đặc trưng pre-trained ImageNet-1k của ResNet50 không đủ độ sâu chi tiết để tách biệt các giống máy bay, và dữ liệu 322 ảnh quá ít để học các đặc trưng tích chập mới từ đầu. Hơn nữa, Muon tích chập gây sụt giảm nặng nề hơn do việc làm phẳng bộ lọc 4D phá vỡ tương quan không gian pixel.

---

## 3. Khuyến nghị Nghiên cứu cho dữ liệu siêu nhỏ (Few-shot)

1.  **Chiến lược mô hình:** Khi dữ liệu huấn luyện cực kỳ nhỏ (< 500 ảnh) và mang tính chất phân loại chi tiết (fine-grained), hãy luôn sử dụng **DINOv3 đóng băng (Linear Probe)** hoặc **SigLIP AdamW**. Tuyệt đối không tinh chỉnh visual encoder của ResNet50 hoặc DINOv3.
2.  **Lựa chọn bộ tối ưu hóa:** Chỉ sử dụng bộ tối ưu hóa trực giao **Muon** khi có kích thước dữ liệu lớn và số bước huấn luyện tích lũy đủ dài để trực giao hóa hội tụ.
