# IELTS Writing Analyzer

Hệ thống ứng dụng Xử lý Ngôn ngữ Tự nhiên (NLP) phân tích và đánh giá tự động bài viết IELTS Writing (Task 1 & Task 2).

## Tính năng chính
- **Module 1 – Lexical Resource:** Đếm từ, từ vựng học thuật (AWL 576 từ), TTR & MTLD thuần Python, phát hiện từ lặp kèm gợi ý đồng nghĩa theo POS, N-gram/collocation, TF-IDF keywords.
- **Module 2 – Grammar:** Tập luật tự xây dựng dựa trên spaCy POS & Dependency Parsing cho 8 nhóm lỗi ngữ pháp + wrapper optional cho LanguageTool.
- **Module 3 – Syntactic Complexity:** Phân loại câu đơn/ghép/phức, mệnh đề phụ, câu bị động, độ dài câu trung bình và đa dạng cấu trúc.
- **Module 4 – Coherence & Cohesion:** Thống kê linking words theo nhóm chức năng, độ tương đồng ngữ nghĩa giữa các câu liên tiếp (Sentence-BERT / fallback TF-IDF), cảnh báo lặp ý & chuyển chủ đề đột ngột.
- **Module 5 – Task Response:** Độ tương đồng ngữ nghĩa đề bài–bài viết, độ phủ từ khóa, kiểm tra số từ mục tiêu (150/250), tín hiệu luận điểm/ví dụ, cảnh báo lạc đề.
- **Module 6 – Band Prediction:** Dự đoán 4 tiêu chí + Overall Band (làm tròn 0.5 chuẩn IELTS) theo 2 chế độ: **Rule-based giải thích được** và **Machine Learning** (`RandomForestRegressor` tốt nhất qua `GroupKFold`).
- **Lịch sử phân tích (SQLite):** Tự động lưu các lần chấm vào `backend/data/history.db` và truy xuất qua `GET /api/history`.
- **Web App (ReactJS + Chart.js):** Biểu đồ Radar/Doughnut/Bar, highlight lỗi ngữ pháp trực tiếp trên văn bản, bài mẫu bấm chạy ngay.

## Cài đặt & Khởi chạy nhanh

```bash
cd /home/xuanthu/Data/NLP/ielts-writing-analyzer
conda activate ielts-nlp

# Chạy Web App (Backend FastAPI + Frontend React đã build sẵn)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại `http://127.0.0.1:8000`.

### Chế độ phát triển Frontend (Vite HMR)
```bash
cd frontend
npm install
npm run dev   # Proxy /api -> http://127.0.0.1:8000
```

## Kiểm thử & Tái lập thực nghiệm
```bash
# Chạy toàn bộ 25+ unit & integration tests
PYTHONPATH=. pytest -v

# Chạy thực nghiệm định lượng & huấn luyện band_model.joblib
PYTHONPATH=. python evaluation/evaluate.py
# Hoặc chế độ ngoại tuyến nhanh (chỉ dùng TF-IDF):
PYTHONPATH=. python evaluation/evaluate.py --tfidf-only
```

## Tài liệu học thuật
- Báo cáo kỹ thuật đầy đủ: `report/technical_report.md`
- Phân tích lỗi TP / FP / FN: `evaluation/error_analysis.md`
- Mô tả bộ dữ liệu kiểm thử: `evaluation/dataset/README.md`
