# Báo cáo Thực nghiệm Khoa học: Đánh giá Dự đoán Thực tế & Cân chuẩn RQ3 trên tập dữ liệu ImageWoof Đuôi dài

**Đường dẫn tài liệu:** `docs/report/imagewoof_rq3_report.md`  
**Ngày thực hiện:** 2026-07-03  
**Mô hình nền tảng:** `CLIP ViT-B/32` (86M params) + Bộ tối ưu hóa **Muon**  
**Tập dữ liệu đối chứng:** `imagewoof_subset_longtailed_randomized`  
**Hạt giống (Seed):** 42  
**Mục tiêu:** Thẩm định khả năng ứng dụng thực tế của mô hình thông qua phân tích gợi ý đa nhãn (Top-3 Accuracy), độ hiệu chuẩn xác suất (Expected Calibration Error), ma trận nhầm lẫn vi mô và các chỉ số đo lường tài nguyên phần cứng vận hành (GPU VRAM, Latency).

---

## 1. Bảng Chỉ số Vận hành & Cân chuẩn Hệ thống (Seed 42)

Dưới đây là các số liệu khoa học đo lường trực tiếp khi mô hình thực hiện suy luận trên 1,966 ảnh kiểm thử:

| Chỉ số khoa học | Giá trị đo lường | Ý nghĩa thực tiễn |
| :--- | :---: | :--- |
| **Top-1 Accuracy** | $81.74\%$ | Tỷ lệ dự đoán đúng nhãn cao nhất chéo 10 giống chó đuôi dài. |
| **Top-3 Accuracy** | **97.51%** | Tỷ lệ nhãn đúng nằm trong top 3 dự đoán của mô hình. |
| **Số ca lỗi Top-1** | 359 ca | Tổng số ca dự đoán sai nhãn Top-1. |
| **Số ca cứu hộ bởi Top-3** | 310 ca | Số lượng ca dự đoán đúng nhãn ở vị trí Top-2 hoặc Top-3. |
| **Tỷ lệ cứu hộ (Rescue Rate)** | **86.35%** | Tỷ lệ lỗi được cứu sống nhờ gợi ý Top-3 thay vì chỉ dùng Top-1. |
| **Mean Top-1 Confidence** | $12.66\%$ | Độ tin cậy trung bình của các dự đoán. |
| **Expected Calibration Error (ECE)** | **69.08%** | Sai số cân chuẩn độ tự tin của xác suất Softmax. |
| **High Confidence Errors** | 0 ca | Số ca sai nghiêm trọng có độ tự tin cao (Softmax $\ge 80\%$). |
| **Inference Latency** | **11.94 ms/image** | Tốc độ suy luận trung bình mỗi ảnh (trên GPU RTX 2050). |
| **Peak GPU VRAM** | **1463 MB** | Bộ nhớ GPU tối đa tiêu thụ. |

---

## 2. Phân tích Hiện trạng Nhầm lẫn Hình thái Vi mô (Confusion Breakdown)

Thống kê chi tiết các lỗi nhầm lẫn nghiêm trọng nhất chéo 10 giống chó ImageWoof:

*   **Cặp Rhodesian_ridgeback $\rightarrow$ English_foxhound:** Chiếm tới **148 ca lỗi** (khoảng $41.2\%$ tổng số lỗi Top-1). Cả hai giống chó này đều có kích thước lớn, lông cực ngắn màu vàng/nâu và tai cụp giống nhau, tạo ra độ tương đồng hình học cực kỳ cao.
*   **Cặp Beagle $\rightarrow$ English_foxhound:** Chiếm **26 ca lỗi**. Sự tương đồng về hoa văn màu sắc (trắng, đen, nâu) của dòng chó săn khiến không gian vector CLIP ViT-B/32 khó phân tách chi tiết.
*   **Cặp Old_English_sheepdog $\rightarrow$ Samoyed:** Chiếm **24 ca lỗi**. Nhầm lẫn xảy ra do đặc trưng lớp lông xù dày màu trắng bao phủ toàn bộ cơ thể.

*   *Khám phá khoa học:* Các lỗi nhầm lẫn này hoàn toàn mang tính chất **đồng đồng sinh học hoặc tương đồng hình thái cục bộ (fine-grained morphological similarity)**. CLIP Muon đã nắm bắt xuất sắc các đặc trưng vĩ mô của thực thể chó, nhưng gặp rào cản phân biệt các lớp có khoảng cách di truyền gần nhau chéo phân bố đuôi dài.

---

## 3. Hiện tượng Thiếu tự tin Cực đoan (Under-confidence) & Giải pháp Hiệu chuẩn

*   **Hiện tượng:** Mô hình dự đoán đúng tới **$81.74\%$** số mẫu, nhưng độ tự tin trung bình (xác suất softmax của nhãn cao nhất) chỉ đạt **$12.66\%$** (tiệm cận mức phân bố ngẫu nhiên $1/10 = 10\%$). Điều này dẫn đến ECE rất lớn đạt **$69.08\%$**.
*   *Lý giải kỹ thuật:* Quá trình retraining Stage 2 trên tập balanced few-shot kết hợp với Tau Normalization nén các logits đầu ra phẳng lại chéo 10 lớp. Sự nén logits này làm phẳng phân phối Softmax, dẫn đến xác suất đầu ra bị co cụm lại gần mức ngẫu nhiên.
*   *Giải pháp đề xuất:* Cần áp dụng kỹ thuật **Temperature Scaling** để hiệu chuẩn lại logits trước khi đưa vào sản xuất (production) nếu muốn sử dụng ngưỡng lọc độ tự tin (confidence thresholding).

---

## 4. Kết luận Định hướng Vận hành Thực tế

1.  **Thiết kế giao diện Top-3:** Với tỷ lệ cứu hộ vượt trội **86.35%** (nâng accuracy lên **97.51%**), các ứng dụng thực tế nên hiển thị giao diện dạng Top-3 gợi ý lựa chọn thay vì chỉ hiển thị 1 kết quả duy nhất.
2.  **Khả năng triển khai biên:** Độ trễ siêu thấp **11.94 ms** (~83 ảnh/giây) và footprint VRAM cực nhẹ **1.46 GB** chứng minh mô hình hoàn toàn đáp ứng tối ưu cho các thiết bị GPU biên/di động cấp thấp như NVIDIA Jetson hoặc GPU laptop RTX 2050.
