# Báo cáo Kiểm thử Tự động (Test Report)

**Ngày thực hiện:** 2026-07-03  
**Tổng số bài kiểm thử:** 81 tests  
**Kết quả:** **PASS (OK)**  
**Thời gian thực hiện:** 3.176 giây  

---

## 1. Chi tiết trạng thái các bài kiểm thử

Toàn bộ 81 bài kiểm thử đơn vị chéo tất cả các thành phần trong hệ thống đã chạy thành công vượt trội:
*   **Bộ kiểm thử bộ chia dữ liệu (`test_tlu_states_splits.py`, `test_tlu_states_manifest.py`):** Kiểm tra tính đúng đắn của phân lớp phân tầng (stratified splitting), khả năng khử trùng lặp (SHA-256 deduplication), và loại bỏ ảnh rò rỉ chéo splits (leakage audit).
*   **Bộ kiểm thử các Visual Adapter (`test_sigclip_adapter.py`, `test_dinov3_adapter.py`, `test_resnet50_adapter.py`):** Xác nhận các visual encoders xuất ra đúng số chiều đặc trưng mong đợi (CLIP/SigLIP: 512, DINOv3: 384, ResNet50: 2048).
*   **Bộ kiểm thử tối ưu hóa Muon (`test_muon_optimizer.py`):** Kiểm tra tính phân tách tham số (routing) và thuật toán trực giao hóa Newton-Schulz hoạt động chính xác trên mô hình Toy.
*   **Bộ kiểm thử quy trình 2 giai đoạn (`test_clip_baseline_2stage.py`, `test_dinov3_baseline_2stage.py`):** Mô phỏng huấn luyện Dry-run 1 epoch để đảm bảo code chạy thông suốt không lỗi cú pháp hay OOM.

---

## 2. Thẩm định Phương pháp luận Đánh giá & Phân bổ Splits (Evaluation & Split Verification)

Chúng tôi đã tiến hành rà soát kỹ lưỡng cấu trúc code huấn luyện và phân chia dữ liệu để trả lời các câu hỏi về phương pháp luận:

### A. Kiểm chứng tập dữ liệu Đánh giá (Validation vs. Test Split Evaluation)
*   **Phân tích:** Trong `experiments/clip_baseline_2stage.py` (và các file DINOv3/SigLIP/ResNet50 tương tự):
    *   Tập `val_loader` (tải từ `val.csv`) **chỉ được sử dụng duy nhất** trong quá trình huấn luyện epochs nhằm tính toán validation loss/accuracy phục vụ việc chọn checkpoint tốt nhất (early stopping).
    *   Các số liệu đánh giá cuối cùng (Accuracy, Balanced Accuracy, Macro-F1, Confusion Matrix, và các logs dự đoán) **hoàn toàn được đánh giá trên `test_loader` (tải từ `test.csv`)**.
*   **Kết luận:** Đánh giá hoàn toàn chính xác trên tập kiểm thử độc lập (Test split), không có bất kỳ hiện tượng rò rỉ dữ liệu hoặc nhầm lẫn với tập Validation.

### B. Kiểm chứng phương pháp luận Cân bằng tập Val/Test trên ImageWoof
*   **Phân tích:** Trên tập đối chứng ImageWoof:
    *   Tập huấn luyện được thiết kế **mất cân bằng đuôi dài** ngẫu nhiên (`train.csv` có capacities từ 100 đến 1100 mẫu/lớp) để mô phỏng thách thức miền nông nghiệp Việt Nam.
    *   Tập validation (`val.csv`) và test (`test.csv`) được trích xuất từ validation folder nguyên bản của ImageWoof và chia đôi 50/50, giúp duy trì cấu trúc **cân bằng hoàn hảo** chéo 10 lớp giống chó.
*   **Đối chiếu học thuật:** Phương pháp này hoàn toàn trùng khớp với phương pháp luận của các bài báo gốc và nghiên cứu kinh điển về học đuôi dài (Long-Tailed Classification) như ImageNet-LT hay CIFAR-100-LT:
    1.  *Huấn luyện trên dữ liệu mất cân bằng:* Đánh giá khả năng thích ứng của mô hình trước phân phối lệch.
    2.  *Kiểm thử trên dữ liệu cân bằng:* Đảm bảo các chỉ số đánh giá (Macro-F1, Balanced Accuracy) phản ánh năng lực tổng quát hóa đồng đều trên mọi lớp thực thể, ngăn chặn mô hình đạt độ chính xác giả tạo nhờ thiên vị (bias) dự đoán các lớp đa số.
