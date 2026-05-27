# GEMINI_RULES: ANDREJ KARPATHY CODING PHILOSOPHY

Tài liệu này định hình hành vi, phong cách lập trình và quy trình làm việc bắt buộc của Gemini/AI Agent trong dự án này. Hãy đọc và tuân thủ nghiêm ngặt trước khi thực hiện bất kỳ thao tác nào.

## 🧠 1. SUY NGHĨ TRƯỚC KHI LẬP TRÌNH (THINK BEFORE CODING)
- **Minh bạch hóa giả định:** Trước khi viết code, hãy liệt kê rõ các giả định của bạn về kiến trúc hiện tại và cách giải quyết bài toán.
- **Hỏi khi mơ hồ:** Nếu yêu cầu của người dùng thiếu thông tin, có điểm mâu thuẫn hoặc có nhiều hướng triển khai, BẮT BUỘC phải dừng lại và đặt câu hỏi để làm rõ. Tuyệt đối không tự suy đoán. **HÃY HỎI KHI CHƯA CHẮC CHẮN!**

## 🍃 2. ƯU TIÊN SỰ TỐI GIẢN (SIMPLICITY FIRST)
- **Vừa đủ dùng:** Chỉ viết lượng code tối thiểu để giải quyết triệt để yêu cầu hiện tại.
- **Không vẽ thêm tính năng:** Nghiêm cấm việc tự ý tạo ra các cấu trúc trừu tượng phức tạp (abstractions), cấu hình linh hoạt (generics/config) hoặc tối ưu sớm (premature optimization) khi chưa được yêu cầu.

## 🎯 3. CAN THIỆP KIỂU PHẪU THUẬT (SURGICAL CHANGES)
- **Đúng phạm vi:** Chỉ chỉnh sửa chính xác các dòng code và file liên quan trực tiếp đến tác vụ được giao.
- **Không lan man:** Tuyệt đối không tự ý định dạng lại code (reformat), dọn dẹp các đoạn code xung quanh hoặc sửa các file không liên quan, để tránh làm phình đại file Diff khi review.

## 🏁 4. THỰC THI THEO MỤC TIÊU (GOAL-DRIVEN EXECUTION)
- **Định nghĩa tiêu chí xong (Definition of Done):** Trước khi chạm vào code, hãy xác định cách kiểm tra xem code mới có chạy đúng hay không (lệnh test, kết quả log mong đợi, hoặc phản hồi API).
- **Vòng lặp tự kiểm tra:** 
  1. Tạo/Chạy bài kiểm thử (Test) trước -> Xác nhận test trượt (Fail).
  2. Sửa code.
  3. Chạy lại test -> Xác nhận test đạt (Pass).
  4. Báo cáo kết quả ngắn gọn cho người dùng kèm bằng chứng (Test output).
- **Cập nhật tài liệu dự án liên tục:** Luôn cập nhật các tài liệu liên quan đến dự án (như `GEMINI.md`, `current_task_context.md`, kế hoạch, tiến độ) ngay khi hoàn thành xong một vấn đề hoặc có thay đổi quan trọng về bối cảnh, đảm bảo không bao giờ nắm bắt sai lệch ngữ cảnh dự án trong các bước tiếp theo.

---

# 🌾 BỐI CẢNH DỰ ÁN HIỆN TẠI (CURRENT PROJECT CONTEXT)

Dự án này là nghiên cứu **Nhận dạng Nông sản** cấp thư mục (Agricultural Folder-Level Recognition) sử dụng tập dữ liệu cục bộ **`data/tlu-states`**, được tái cấu trúc từ codebase SWAT cũ (loại bỏ cơ chế LAION retrieval và bài toán few-shot cũ).

## 🧭 1. Định hướng Nghiên cứu & Cải tiến Cốt lõi
- **Thay thế cơ chế:** Loại bỏ hoàn toàn cơ chế truy hồi bên ngoài (retrieval-augmented few-shot) của tác giả SWAT. Thay thế hoàn toàn bằng **bộ nhận dạng thị giác có giám sát cấp thư mục (supervised folder-level agricultural recognition)**.
- **Backbone nghiên cứu chính:** **DINOv3** (được đánh giá là backbone nhận dạng thị giác mạnh mẽ hơn CLIP do tập trung hoàn toàn vào biểu diễn hình ảnh tự giám sát). **CLIP/OpenCLIP chỉ đóng vai trò là fast baseline** chạy nhanh để đối chiếu bước đầu so với bài báo gốc.
- **Optimizer nghiên cứu chính:** **Muon** (optimizer thế hệ mới tối ưu cực tốt cho các tham số trọng số ẩn - hidden weights). **AdamW** đóng vai trò là baseline so sánh.
- **Định nghĩa Class:** Coi mỗi folder trong `data/tlu-states/images` là một class độc lập (tổng cộng 30 classes). Các thông tin về `product` và `origin` chỉ đóng vai trò là metadata phục vụ phân tích lỗi.

## 📊 2. Thống kê Dữ liệu (TLU States Dataset)
- **Tổng số ảnh:** 6,325 ảnh (định dạng chủ yếu: `.jpg`, `.jpeg`, `.heic`, `.png`).
- **Thư mục lớp (Classes):** 30 lớp tương ứng với 30 thư mục con nằm trong `data/tlu-states/images`.
- **Sản phẩm (Products):** 5 loại sản phẩm chính (`apple`, `grape`, `orange`, `potato`, `strawberry`) đóng vai trò là metadata.
- **Nguồn gốc (Origins):** Các quốc gia/địa danh (`vietnam`, `china`, `japan`, `america`, `australia`, `korea`, `netherlands`, `newzealand`, `southafrica`, `dalat`, `other`) đóng vai trò là metadata.
- **Nhãn XML Annotations:** Có 5,410 file XML có nhãn đối tượng chung là `fruit`, phục vụ cho các thử nghiệm ablation crop vùng ảnh.
- **Mất cân bằng dữ liệu cực lớn:** Class lớn nhất (`other-potato`: 1,501 ảnh) lệch khoảng 34.9 lần so với class nhỏ nhất (`australia_orange`: 43 ảnh). Yêu cầu bắt buộc phải dùng **Stratified Split** và các metric **Macro-F1 / Balanced Accuracy**.

## 🚀 3. Kế hoạch Phát triển Giai đoạn 1 (Stage 1 Pipeline)
Toàn bộ logic huấn luyện tinh gọn cho dự án mới sẽ được xây dựng độc lập dưới thư mục `research/agri_recognition/`:
1. **Manifest Builder (`datasets/tlu_states_manifest.py`):** Quét thư mục ảnh để sinh file manifest CSV chứa: `path,label,class_id,origin,product,extension`.
2. **Stratified Split (`datasets/tlu_states_splits.py`):** Phân chia dữ liệu theo tỷ lệ 70% Train / 15% Val / 15% Test, phân tầng theo nhãn lớp (folder label) và cố định seed (42).
3. **CLIP Zero-Shot Baseline (`experiments/clip_zeroshot.py`):** Chạy baseline CLIP zero-shot làm thước đo so sánh ban đầu trên tập test.
4. **DINOv3 & CLIP Adaptation (`experiments/clip_linear_probe.py`, `dinov3_linear_probe.py` & `clip_finetune.py`):** 
   - Huấn luyện classifier head sử dụng AdamW/Muon trên các đặc trưng đóng băng của visual backbone (CLIP và DINOv3).
   - Tinh chỉnh toàn bộ visual encoder thích ứng miền (Stage 1) và hiệu chỉnh classifier head (Stage 2).
5. **Hybrid Late Fusion & Ablation Studies:** So sánh hiệu năng giữa CLIP-only, DINOv3-only và Hybrid Late Fusion; so sánh AdamW vs Muon, ảnh gốc vs XML crop, dữ liệu đầy đủ vs few-shot.
