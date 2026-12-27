# Báo cáo kỹ thuật: Hệ thống phân tích và đánh giá bài viết IELTS (IELTS Writing Analyzer)

**Môn học:** Xử lý ngôn ngữ tự nhiên (NLP)  
**Mã nguồn dự án:** `ielts-writing-analyzer/`

---

## 1. Tổng quan đề tài & mục tiêu

**IELTS Writing Analyzer** là một hệ thống NLP có khả năng giải thích được (*explainable NLP pipeline*), hỗ trợ người học phân tích toàn diện bài viết IELTS Writing (Task 1 & Task 2) theo 4 tiêu chí chấm điểm chính thức:
1. **Task Response / Task Achievement (TR/TA)**
2. **Coherence & Cohesion (CC)**
3. **Lexical Resource (LR)**
4. **Grammatical Range & Accuracy (GRA)**

### Mục tiêu chính
- Xây dựng pipeline tiền xử lý và phân tích đa chiều chạy hoàn toàn nội bộ (tùy chọn tăng cường ngữ nghĩa bằng Sentence-BERT cục bộ).
- Tự triển khai các thuật toán NLP cốt lõi có tính minh bạch cao (MTLD hai chiều, bộ quy tắc ngữ pháp dựa trên POS & cây phụ thuộc, phân loại cấu trúc câu, đo mạch lạc, trích xuất đặc trưng học máy).
- Đánh giá định lượng có khả năng tái lập (`random_state=42`) thông qua 3 thực nghiệm so sánh: phát hiện lỗi ngữ pháp, dự đoán band điểm (ML vs Rule-based với `GroupKFold` chống rò rỉ dữ liệu), và đo độ tương đồng ngữ nghĩa (TF-IDF vs Sentence-BERT).

---

## 2. Kiến trúc hệ thống & luồng xử lý

Hệ thống gồm tầng Backend (**FastAPI + Python NLP pipeline**), tầng Frontend (**React/Vite** giao diện trực quan hóa kết quả), và bộ công cụ đánh giá ngoại tuyến (`evaluation/`).

```mermaid
flowchart TD
    A["Người dùng nhập Prompt, Task Type & Bài luận"] --> B["Preprocess (spaCy en_core_web_sm)"]
    B --> C1["Module 1: Lexical Resource"]
    B --> C2["Module 2: Grammar (Rule-based + Optional LanguageTool)"]
    B --> C3["Module 3: Syntactic Complexity"]
    B --> C4["Module 4: Coherence & Cohesion"]
    B --> C5["Module 5: Task Response"]
    C1 --> D["Feature Extraction (34 đặc trưng số)"]
    C2 --> D
    C3 --> D
    C4 --> D
    C5 --> D
    D --> E1["Rule-based Rubric Scorer"]
    D --> E2["ML Regressor (band_model.joblib)"]
    E1 --> F["JSON Response (điểm 4 tiêu chí, Overall, lỗi chi tiết & gợi ý)"]
    E2 --> F
    F --> G["Web UI: Highlights, Biểu đồ & Feedback"]
```

---

## 3. Phương pháp NLP chi tiết (Module 1–6)

Bảng dưới đây phân tách rõ **phần nhóm tự triển khai** và **thư viện nền tảng được sử dụng**:

| Module | Phần nhóm tự triển khai | Thư viện / Mô hình nền tảng |
|---|---|---|
| **Preprocess** (`preprocess.py`) | Chuẩn hóa khoảng trắng giữ nguyên cấu trúc đoạn văn (`\n\n`), tách `word_tokens` và `content_tokens` trong cấu trúc `PreprocessedEssay` dùng chung 1 lần cho mọi module | `spaCy` (`en_core_web_sm`): tokenization, sentence segmentation, POS tagging, lemmatization, dependency parsing |
| **Module 1: Lexical** (`lexical.py`) | Thuật toán **MTLD hai chiều** (McCarthy & Jarvis, 2010), công thức tổng hợp `vocabulary_diversity`, trích xuất **collocation theo mẫu POS** (bigram/trigram), danh sách `_FALLBACK_SYNONYMS`, phát hiện từ lặp & sinh feedback | `NLTK WordNet` (đồng nghĩa theo POS), `Scikit-learn TfidfVectorizer` (từ khóa đại diện), danh sách `awl.json` (Coxhead AWL) |
| **Module 2: Grammar** (`grammar.py`) | **8 bộ kiểm tra quy tắc tự viết** dựa trên POS tag + cây phụ thuộc (`nsubj`, `head`, `dep_`): hòa hợp chủ–vị, mạo từ (có ngoại lệ ngữ âm `a/an` & từ không đếm được), thì động từ, số ít–số nhiều, giới từ (19 regex collocation), trật tự từ, cấu trúc câu (fragment/run-on), dấu câu; loại trừ trùng lặp theo `(category, start_char, end_char)` | `spaCy` POS/morph/dependency; tùy chọn `language_tool_python` (tắt mặc định để chạy ngoại tuyến ổn định) |
| **Module 3: Syntax** (`syntax.py`) | Phân loại câu `simple` / `compound` / `complex` bằng nhãn phụ thuộc (`advcl`, `ccomp`, `acl`, `relcl`, `csubj`, `conj`, `cc`), nhận diện câu bị động (`nsubjpass`/`auxpass`), tính **Shannon entropy chuẩn hóa** cho `structure_diversity` | `spaCy` dependency parser |
| **Module 4: Coherence** (`coherence.py`) | Từ điển **5 nhóm liên từ học thuật** (`addition`, `contrast`, `cause_effect`, `example`, `sequence_conclusion`), thuật toán phát hiện cảnh báo `repetition` (≥ 0.85), `topic_shift` (< 0.15), `low_linking`, `short_paragraphs`, cơ chế fallback an toàn từ SBERT sang TF-IDF | `sentence-transformers` (`all-MiniLM-L6-v2` trên CPU), `Scikit-learn TfidfVectorizer`, `NumPy` cosine similarity |
| **Module 5: Task Response** (`task_response.py`) | Trích xuất từ khóa đề bài loại trừ từ hướng dẫn chung (`GENERIC_PROMPT_WORDS`), tính tỷ lệ bao phủ từ khóa, kiểm tra tín hiệu luận điểm (`THESIS_MARKERS`) và ví dụ (`SUPPORTING_MARKERS`), luật cảnh báo lạc đề (`similarity < 0.30` **và** `coverage < 0.35`) | `spaCy` lemmatization, embedding encoder dùng chung từ Module 4 (`Sentence-BERT` / `TF-IDF`) |
| **Module 6: Band Scoring** (`scoring.py`) | Ánh xạ **34 đặc trưng số** (`FEATURE_NAMES`), 4 hàm chấm điểm rule-based minh bạch theo rubric, quy tắc làm tròn chính thức IELTS (`floor(x * 2 + 0.5) / 2`), sinh summary feedback ưu tiên tiêu chí yếu nhất | `Scikit-learn` (`LinearRegression`, `RandomForestRegressor`, `StandardScaler + SVR`), `joblib` |

---

## 4. Bộ dữ liệu kiểm thử & thiết kế thực nghiệm

> **Tính minh bạch dữ liệu:** Do hạn chế quyền truy cập tập thi thật trong môi trường ngoại tuyến, nhóm biên soạn **bộ dữ liệu tổng hợp chuẩn rubric IELTS** tại `evaluation/dataset/` phục vụ kiểm thử tái lập. Chi tiết schema và cách thay thế bằng dữ liệu Kaggle được ghi rõ tại [README.md](file:///home/xuanthu/Data/NLP/ielts-writing-analyzer/evaluation/dataset/README.md).

### Thành phần dữ liệu
1. **`essays.json` (24 bài luận):**
   - 6 bài Task 1 + 18 bài Task 2, trải từ **Band 4.0 đến Band 8.5** trên nhiều chủ đề (giáo dục, công nghệ/AI, môi trường, đô thị hóa, sức khỏe, biểu đồ dữ liệu).
   - Phân bổ cho **12 tác giả (`author_01`–`author_12`)**, mỗi tác giả viết đúng 2 bài.
   - Chứa **2 bài lạc đề có chủ đích (`E04`, `E12`)** để kiểm chứng Module 5.
2. **`grammar_benchmark.json` (32 câu):**
   - **24 câu lỗi** (3 câu cho mỗi loại trong 8 nhóm lỗi ngữ pháp của Module 2).
   - **8 câu sạch** (`expected_categories: []`) để đo tỷ lệ **False Positive (FP)**.

### Thiết kế 3 thực nghiệm (`evaluation/evaluate.py`, `random_state=42`)
- **Thực nghiệm 1 — Grammar Detection:** So sánh bộ quy tắc tùy chỉnh (dựa trên spaCy POS + dependency parsing) với **Simple Regex Baseline** trên 32 câu bằng Precision, Recall, F1, Clean FPR và Accuracy từng loại lỗi.
- **Thực nghiệm 2 — IELTS Band Prediction:** So sánh **Rule-based Rubric** với 3 mô hình học máy (`LinearRegression`, `RandomForestRegressor`, `SVR`). Sử dụng **`GroupKFold(n_splits=4)` theo `author_id`** nhằm loại bỏ hoàn toàn **data leakage** giữa tập huấn luyện và tập kiểm thử. Chỉ số đánh giá gồm **MAE, RMSE và Quadratic Weighted Kappa (QWK)** trên các bin nửa band (`round(score * 2)`). Mô hình ML tốt nhất được huấn luyện lại và lưu vào `backend/data/band_model.joblib`.
- **Thực nghiệm 3 — Semantic Relevance:** So sánh **TF-IDF Cosine** và **Sentence-BERT Cosine (`all-MiniLM-L6-v2`)** qua độ tách biệt trung bình giữa nhóm bài đúng đề (`on-topic`) và lạc đề (`off-topic`), cùng độ chính xác phân loại tại ngưỡng `0.30`.

---

## 5. Kết quả đánh giá định lượng & so sánh phương pháp

Số liệu dưới đây được đo trực tiếp bằng `PYTHONPATH=. python evaluation/evaluate.py` (chế độ đầy đủ có Sentence-BERT `all-MiniLM-L6-v2`, cố định `random_state=42`) và lưu tại [results.json](file:///home/xuanthu/Data/NLP/ielts-writing-analyzer/evaluation/results.json).

### Bảng 5.1 — Thực nghiệm 1: Phát hiện lỗi ngữ pháp (32 câu, 8 nhóm lỗi + 8 câu sạch)
| Hệ thống | TP | FP | FN | Precision | Recall | F1 | Clean FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom Rule-based (spaCy + dep) | 21 | 2 | 3 | 0.9130 | 0.8750 | **0.8936** | **0.0000** |
| Simple Regex Baseline | 13 | 2 | 11 | 0.8667 | 0.5417 | 0.6667 | 0.1250 |

Nhận xét: Hệ thống luật tự xây dựng dựa trên POS Tagging và Dependency Parsing đạt **F1 = 0.8936** (vượt +22.7 điểm phần trăm so với baseline regex thuần) và giữ **Clean FPR = 0.0000** (không báo nhầm trên 8 câu sạch). Đạt F1 = 1.0000 trên 5 nhóm lỗi (`tense`, `singular_plural`, `preposition`, `word_order`, `punctuation`), còn nhóm `sentence_structure_error` khó nhất (F1 = 0.4000).

### Bảng 5.2 — Thực nghiệm 2: Dự đoán độc lập 4 tiêu chí & tổng hợp Overall trên **1.000 bài IELTS thật** (`ndtran0101/writing9-ielts-essays`, cân bằng 100 bài/mức từ Band 4.0 → 8.5, `GroupKFold n_splits=4` theo nhóm đề)
| Phương pháp | Số đặc trưng | Overall MAE | Overall RMSE | Overall QWK |
|---|---:|---:|---:|---:|
| `rule_based` | 47 | 1.3400 | 1.6177 | 0.1488 |
| `linear_regression` | 47 | 1.0030 | 1.2347 | 0.4485 |
| `ridge` (StandardScaler + L2) | 47 | 0.9905 | 1.2238 | 0.4527 |
| `random_forest` | 47 | 0.9755 | **1.2078** | 0.4472 |
| `gradient_boosting` | 47 | 0.9865 | 1.2169 | 0.4266 |
| `svr` (StandardScaler + RBF) **(Best ML)** | 47 | **0.9740** | 1.2260 | **0.4676** |
| `ridge_hybrid` (47 NLP + 384 SBERT) | 431 | 1.0165 | 1.2735 | 0.4480 |
| `svr_hybrid` (47 NLP + 384 SBERT) | 431 | 1.0245 | 1.2493 | 0.4084 |

#### Đánh giá riêng từng tiêu chí (`svr`, `band-model-v3-real1000`, 1.000 bài thật)
| Tiêu chí IELTS | MAE | RMSE | QWK |
|---|---:|---:|---:|
| `task_response` | 0.7915 | 1.0937 | **0.4255** |
| `coherence_cohesion` | **0.7410** | **1.0414** | 0.4052 |
| `lexical_resource` | 1.3025 | 1.5957 | 0.4180 |
| `grammatical_range` | 1.5145 | 1.8626 | 0.4211 |

**Nested GroupKFold CV không thiên lệch (`outer=4, inner=3`):** MAE = **0.9815**, RMSE = **1.2320**, QWK = **0.4548** (`svr` thắng 3/4 outer folds). Trên 1.000 bài thật, `svr` (47 đặc trưng ngôn ngữ) vượt trội hơn 3 lần `rule_based` (`0.1488`) và cũng vượt việc ghép thô 384 chiều embedding chủ đề (`ridge_hybrid` `0.4480`, `svr_hybrid` `0.4084`) — minh chứng thực nghiệm rõ ràng rằng *mô hình phức tạp nhiều chiều hơn không mặc định tốt hơn* khi chưa fine-tune embedding riêng cho tác vụ chấm bài.

### Bảng 5.3 — Thực nghiệm 3: Đo độ tương đồng ngữ nghĩa (Đề bài – Bài luận, trên tập 24 bài có nhãn off-topic)
| Phương pháp | Mean On-Topic | Mean Off-Topic | Separation Margin | Accuracy (@0.30) |
|---|---:|---:|---:|---:|
| TF-IDF Cosine | 0.1335 | 0.0239 | 0.1096 | 0.0833 |
| Sentence-BERT Cosine (`all-MiniLM-L6-v2`) | **0.6859** | **0.1745** | **0.5114** | **1.0000** |

Nhận xét: **Sentence-BERT (`all-MiniLM-L6-v2`)** vượt trội rõ rệt so với TF-IDF: biên tách biệt giữa bài đúng đề (`0.6859`) và bài lạc đề (`0.1745`) đạt **0.5114** (rộng gấp ~4.7 lần TF-IDF), giúp phân loại đúng **100% (24/24 bài)** ở ngưỡng `0.30`, trong khi TF-IDF bị thấp điểm khi thí sinh diễn đạt lại (paraphrase) đề bài bằng từ đồng nghĩa.

### Bảng 5.4 — Thực nghiệm 4: Ablation Study 6 cấu hình trên **1.000 bài IELTS thật** (`svr`, `GroupKFold`)
| Cấu hình | Thành phần đặc trưng | Số đặc trưng | MAE | RMSE | QWK |
|---|---|---:|---:|---:|---:|
| A | Lexical only (AWL, TTR, MTLD, MATTR, HD-D...) | 11 | 1.0940 | 1.3528 | 0.3391 |
| B | Lexical + Grammar | 14 | 0.9715 | 1.2382 | **0.4786** |
| C | B + Syntax (Clause & T-unit: MLT, MLC, C/T, DC/C) | 27 | 0.9800 | 1.2500 | 0.4600 |
| D | C + Coherence (TF-IDF) | 39 | 0.9715 | 1.2295 | 0.4760 |
| E | D + Task Response (TF-IDF) | 47 | **0.9640** | **1.2192** | 0.4782 |
| F | Full NLP + SBERT Similarity | 47 | 0.9740 | 1.2260 | 0.4676 |

Nhận xét nghiên cứu: Trên tập **1.000 bài thật**, hai nhóm đặc trưng đóng góp mạnh nhất cho QWK là **Lexical + Grammar** (A → B tăng mạnh **+0.1395 QWK**, giảm MAE `-0.1225`) và **Task Response + Coherence** (E đạt MAE thấp nhất **0.9640**, RMSE thấp nhất **1.2192**). Kết quả cũng cho thấy để vượt ngưỡng QWK > 0.65 trên dữ liệu thật cần bổ sung bộ phát hiện lỗi ngữ pháp sâu hơn (GEC/LanguageTool) vì `grammatical_range` hiện vẫn có MAE cao nhất (`1.5145`).

---

## 6. Phân tích lỗi & giới hạn hệ thống

Chi tiết các ca TP/FP/FN cụ thể được trình bày trong [error_analysis.md](file:///home/xuanthu/Data/NLP/ielts-writing-analyzer/evaluation/error_analysis.md). Tóm tắt các giới hạn chính:
- **Ngữ pháp rule-based:** Có thể sinh FP với danh từ trừu tượng không đếm được ngoài `UNCOUNTABLE_NOUNS`, và bỏ sót (FN) các collocation giới từ hiếm ngoài 19 regex hoặc comma splice dưới 45 từ.
- **Từ vựng:** Từ khóa chủ đề của đề bài xuất hiện ≥ 3 lần vẫn có thể bị liệt kê là lặp từ; `awl.json` dựa trên headwords nên chưa bao quát hết toàn bộ *word family*.
- **Mạch lạc & Task Response:** Chế độ fallback `TF-IDF` nhạy với paraphrase; hệ thống chưa đánh giá sâu logic lập luận hay việc trả lời đầy đủ tất cả các vế của câu hỏi phức.
- **Quy mô dữ liệu:** Bộ benchmark 24 bài đủ để kiểm chứng pipeline và minh họa `GroupKFold`, nhưng cần mở rộng lên tập dữ liệu thực tế lớn hơn (hàng trăm/nghìn bài) trước khi khẳng định khả năng tổng quát hóa của mô hình ML trong môi trường sản phẩm.

---

## 7. Hướng dẫn cài đặt & tái lập kết quả

```bash
# 1. Di chuyển vào thư mục dự án
cd /home/xuanthu/Data/NLP/ielts-writing-analyzer

# 2. Kích hoạt môi trường conda
conda activate ielts-nlp

# 3. Cài đặt phụ thuộc & mô hình spaCy (nếu chưa cài)
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 4. Chạy bộ kiểm thử tự động (25 unit & integration tests)
PYTHONPATH=. pytest -v

# 5. Chạy toàn bộ thực nghiệm đánh giá (có Sentence-BERT nếu có mạng tải model)
PYTHONPATH=. python evaluation/evaluate.py

# Hoặc chạy nhanh chế độ ngoại tuyến chỉ dùng TF-IDF:
PYTHONPATH=. python evaluation/evaluate.py --tfidf-only

# 6. Khởi chạy Web App (Backend FastAPI + Frontend React đã build sẵn)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
# Truy cập http://127.0.0.1:8000 trên trình duyệt
```

Sau khi chạy xong:
- Số liệu định lượng được lưu tại `evaluation/results.json`.
- Mô hình ML tốt nhất được tự động lưu tại `backend/data/band_model.joblib` và sẵn sàng sử dụng qua tùy chọn `scoring_mode="ml"` ở Backend API.
