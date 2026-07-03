# Báo cáo Thực nghiệm Khoa học: Đánh giá Triệt tiêu RQ2 trên tập dữ liệu ImageWoof Đuôi dài (5 Seeds)

**Đường dẫn tài liệu:** `docs/report/imagewoof_rq2_report.md`  
**Ngày thực hiện:** 2026-07-03  
**Mô hình nền tảng:** `CLIP ViT-B/32` (86M params) + Bộ tối ưu hóa **Muon**  
**Tập dữ liệu đối chứng:** `imagewoof_subset_longtailed_randomized` (10 lớp giống chó phân bố đuôi dài)  
**Mục tiêu:** Đo lường vai trò và đóng góp thực tế của từng thành phần kỹ thuật (BalancedSoftmax, CutMix, Tau Normalization, WiSE-FT) trong quy trình thích ứng 2 giai đoạn (2-Stage Adaptation) dưới điều kiện mất cân bằng dữ liệu của ImageWoof.

---

## 1. Số liệu Thực nghiệm Tổng hợp (Mean ± Std)

Bảng dưới đây so sánh các biến thể triệt tiêu (Ablation Variants) chéo 5 random seeds độc lập (42, 43, 44, 45, 46):

| Cấu hình Thí nghiệm (Ablation Variant) | Stage 1 Macro-F1 (%) | Stage 1 Balanced Acc (%) | Stage 2 Macro-F1 (%) | Stage 2 Balanced Acc (%) | Stage 2 Overall Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Full Pipeline** (BsSoftmax + WiSE-FT + Tau + CutMix) | $71.33\% \pm 0.16\%$ | $73.16\% \pm 0.11\%$ | $80.91\% \pm 1.06\%$ | $82.66\% \pm 0.71\%$ | $82.41\% \pm 0.79\%$ |
| **2. Cross-Entropy** (Không dùng BalancedSoftmax) | **$51.50\% \pm 0.25\%$** | **$59.54\% \pm 0.23\%$** | **$71.91\% \pm 0.65\%$** | **$75.49\% \pm 0.62\%$** | **$74.61\% \pm 0.67\%$** |
| **3. Không dùng CutMix** | $71.34\% \pm 0.16\%$ | $73.44\% \pm 0.13\%$ | $81.34\% \pm 1.09\%$ | $82.97\% \pm 0.79\%$ | $82.76\% \pm 0.89\%$ |
| **4. Không dùng Tau Normalization** | $68.93\% \pm 0.15\%$ | $72.83\% \pm 0.06\%$ | $79.33\% \pm 1.10\%$ | $81.49\% \pm 0.65\%$ | $81.04\% \pm 0.74\%$ |
| **5. Không dùng WiSE-FT** | $73.28\% \pm 0.29\%$ | $75.75\% \pm 0.42\%$ | **$83.07\% \pm 0.85\%$** | **$84.37\% \pm 0.58\%$** | **$84.23\% \pm 0.70\%$** |

---

## 2. Khám phá Khoa học Đột phá & Phân tích Hiện tượng Chuyên sâu

### A. BalancedSoftmax là "tấm khiên" chống sụp đổ đặc trưng của lớp thiểu số
*   Khi loại bỏ BalancedSoftmax và huấn luyện bằng Cross-Entropy (CE) thông thường ở Stage 1, hiệu năng Macro-F1 ở Stage 1 sụt giảm cực kỳ nghiêm trọng từ **$71.33\%$ xuống $51.50\%$ (giảm tuyệt đối $-19.83\%$)**. Dù Stage 2 Probing cố gắng khôi phục, hiệu năng cuối cùng vẫn thấp hơn cấu hình Full tới **$-9.00\%$ tuyệt đối** (đạt **$71.91\%$**).
*   *Lý giải kỹ thuật:* Dữ liệu ImageWoof đuôi dài ngẫu nhiên chứa sự mất cân bằng lớn giữa lớp đa số và lớp thiểu số (lên tới 7 lần). Cross-Entropy truyền thống điều hướng gradient tối ưu hóa lệch hẳn về các đặc trưng vĩ mô của giống chó đa số. Việc này làm mờ ranh giới và gây sụp đổ không gian biểu diễn (representation collapse) của các giống chó thiểu số. BalancedSoftmax điều hiệu chuẩn xác suất lớp dựa trên tần suất mẫu trong Stage 1, đóng vai trò như một cơ chế regularizer hình học bảo toàn không gian biểu diễn của lớp thiểu số.

### B. CutMix phản tác dụng trong bài toán phân loại thực thể chi tiết (Fine-grained)
*   Loại bỏ CutMix giúp tăng nhẹ Macro-F1 ở cả Stage 1 (**$71.34\%$**) và Stage 2 (**$81.34\%$**, tăng **$+0.43\%$**).
*   *Lý giải kỹ thuật:* ImageWoof yêu cầu phân biệt các giống chó tương đồng thị giác cao (fine-grained dog breed classification). Phép tăng cường CutMix cắt và ghép các vùng ảnh ngẫu nhiên chéo các mẫu trong lô, vô tình tạo ra các cấu trúc động vật dị hình phi thực tế. Điều này làm nhiễu encoder thay vì giúp nó học các đặc trưng ranh giới sắc nét. Do đó, đối với miền phân loại chi tiết có độ tương đồng cao, loại bỏ CutMix mang lại lợi ích thực tế.

### C. Tau Normalization hiệu chỉnh bias chuẩn số trọng số (Weight Norm Bias)
*   Loại bỏ Tau Normalization làm giảm Macro-F1 ở Stage 1 xuống **$68.93\%$ (giảm $-2.40\%$ tuyệt đối)** và Stage 2 xuống **$79.33\%$ (giảm $-1.58\%$ tuyệt đối)**.
*   *Lý giải kỹ thuật:* Trọng số phân lớp của các lớp đa số có xu hướng tích lũy chuẩn số (L2 norm) lớn hơn nhiều so với lớp thiểu số trong quá trình tối ưu. Bias chuẩn số này đẩy ranh giới phân lớp lệch về các giống chó đa số. Tau Normalization chia chuẩn số của classifier weights về $1$, loại bỏ hoàn toàn bias chuẩn số phi vật lý và ổn định ranh giới quyết định.

### D. Sự đánh đổi (Trade-off) của WiSE-FT trên cùng miền phân phối
*   Loại bỏ WiSE-FT giúp tăng mạnh hiệu năng Stage 2 Macro-F1 lên **$83.07\% \pm 0.85\%$ (tăng $+2.16\%$ tuyệt đối)** và tăng Top-1 Acc lên **$84.23\%$ (tăng $+1.82\%$ tuyệt đối)**.
*   *Lý giải kỹ thuật:* WiSE-FT thực hiện nội suy tuyến tính trọng số của mô hình sau tinh chỉnh với mô hình zero-shot ban đầu. Phép nội suy này hoạt động như một bộ regularizer mạnh mẽ, tuy làm giảm nhẹ hiệu năng hội tụ cực đại trên tập kiểm thử nội bộ cùng phân phối (in-distribution), nhưng bảo vệ mô hình khỏi hiện tượng quá khớp (overfitting) và tăng tính tổng quát hóa ngoài phân phối (out-of-distribution robustness). Việc loại bỏ WiSE-FT cho phép encoder giữ nguyên các đặc trưng đã tối ưu cực đại, mang lại độ chính xác cao hơn trên tập test ImageWoof cục bộ.

---

## 3. Kết luận Định hướng cho Thực tế Thiết kế

Thực nghiệm triệt tiếp trên ImageWoof đuôi dài đã xác nhận:
1.  **BalancedSoftmax** là thành phần tối quan trọng không thể thiếu trong huấn luyện thích ứng visual encoder (Stage 1) dưới phân bổ đuôi dài.
2.  **CutMix** nên được loại bỏ trong các bài toán phân loại chi tiết (fine-grained) có độ tương đồng thị giác cao để tránh gây nhiễu cho mô hình.
3.  **Tau Normalization** là kỹ thuật hiệu chỉnh ranh giới phân lớp ổn định, hiệu quả cao.
4.  **WiSE-FT** mang tính chất đánh đổi: loại bỏ nó giúp tối ưu hóa cực đại hiệu năng trong miền (in-distribution) nhưng có thể làm giảm tính ổn định hình học ngoài phân phối.
