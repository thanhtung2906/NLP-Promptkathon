# Bộ dữ liệu đánh giá IELTS Writing Analyzer

> **Lưu ý minh bạch:** Đây là bộ dữ liệu **tổng hợp được biên soạn theo rubric chính thức của IELTS** (*curated synthetic/rubric-aligned evaluation dataset*), được tạo riêng nhằm phục vụ việc **kiểm thử và tái lập (reproducible) các thực nghiệm NLP ngoại tuyến** trong khuôn khổ đồ án môn học. Các điểm số tham chiếu phản ánh đặc trưng ngôn ngữ tương ứng với từng dải band (4.0–8.5) nhưng không thay thế cho việc chấm điểm bởi giám khảo IELTS thực tế.

## 1. Cấu trúc các tệp dữ liệu

### `essays.json` (24 bài luận)
Gồm **6 bài Task 1** và **18 bài Task 2**, trải đều từ Band **4.0 đến 8.5**, bao phủ 6 nhóm chủ đề chính:
- **Education** (đại học miễn phí, học trực tuyến)
- **Technology** (AI & việc làm, mạng xã hội)
- **Environment** (biến đổi khí hậu, rác thải nhựa)
- **Urbanization** (giao thông công cộng & nhà ở đô thị)
- **Health** (thuế đồ ăn nhanh & y tế dự phòng)
- **Task 1 Data Reports** (biểu đồ năng lượng tái tạo, dân số đô thị, tiêu thụ nước hộ gia đình)

Ngoài ra, bộ dữ liệu chủ đích bao gồm **2 bài lạc đề (`is_off_topic: true`)** để kiểm chứng khả năng phát hiện lệch đề của Module 5 (*Task Response*).

| Trường | Kiểu dữ liệu | Mô tả |
|---|---|---|
| `id` | `string` | Mã định danh bài luận (`E01`–`E24`) |
| `author_id` | `string` | Mã người viết (`author_01`–`author_12`, mỗi người viết 2 bài) |
| `task_type` | `string` | `"task1"` hoặc `"task2"` |
| `prompt` | `string` | Đề bài IELTS Writing |
| `essay` | `string` | Nội dung bài luận hoàn chỉnh |
| `is_off_topic` | `bool` | `true` nếu bài viết lạc đề so với `prompt` |
| `task_response` | `float` | Điểm tham chiếu tiêu chí TR/TA (bước 0.5) |
| `coherence_cohesion` | `float` | Điểm tham chiếu tiêu chí CC (bước 0.5) |
| `lexical_resource` | `float` | Điểm tham chiếu tiêu chí LR (bước 0.5) |
| `grammatical_range` | `float` | Điểm tham chiếu tiêu chí GRA (bước 0.5) |
| `overall` | `float` | Điểm tổng quan làm tròn theo quy tắc IELTS (bước 0.5) |

### Phân bố Band điểm & chống rò rỉ dữ liệu (`author_id`)
- Các bài luận được phân bổ cho **12 tác giả (`author_01`–`author_12`)**, mỗi tác giả viết đúng 2 bài ở dải điểm tương đương nhau (phản ánh thực tế năng lực viết tương đối ổn định của một thí sinh).
- Khi huấn luyện và đánh giá mô hình ML dự đoán band (Experiment 2), `evaluate.py` sử dụng **`GroupKFold(n_splits=4)` theo `author_id`**. Nhờ vậy, tất cả bài viết của cùng một tác giả luôn nằm trọn trong cùng một fold (train **hoặc** test), ngăn chặn hiện tượng **data leakage** do mô hình ghi nhớ phong cách viết của tác giả thay vì học đặc trưng chất lượng bài luận.

### `grammar_benchmark.json` (32 câu gán nhãn)
Gồm **24 câu chứa lỗi** (3 câu cho mỗi loại trong 8 nhóm lỗi ngữ pháp của Module 2) và **8 câu đúng ngữ pháp** (`expected_categories: []`) để đo chính xác tỷ lệ **False Positive (FP)**.

| Trường | Kiểu dữ liệu | Mô tả |
|---|---|---|
| `id` | `string` | Mã câu (`G01`–`G32`) |
| `sentence` | `string` | Câu tiếng Anh đầu vào |
| `expected_categories` | `list[str]` | Danh sách nhóm lỗi kỳ vọng (`[]` nếu câu sạch) |
| `note` | `string` | Ghi chú giải thích lỗi hoặc lý do kiểm thử FP |

## 2. Cách thay thế bằng dữ liệu bên ngoài (Kaggle / Corpus thực)

Để đánh giá trên dữ liệu thực tế lớn hơn (ví dụ: *IELTS Writing Scored Essays Dataset* trên Kaggle):
1. Chuyển đổi tệp CSV thành định dạng JSON khớp schema của `essays.json` ở trên.
2. Nếu dữ liệu gốc không có `author_id`, có thể gán mã duy nhất cho từng hàng hoặc nhóm theo ID thí sinh (nếu có) để giữ nguyên cơ chế `GroupKFold`.
3. Đặt lại đường dẫn tệp trong `evaluation/evaluate.py` hoặc ghi đè `evaluation/dataset/essays.json`, sau đó chạy lại:
   ```bash
   python evaluation/evaluate.py
   ```
