# Phân tích lỗi hệ thống (Error Analysis)

Tài liệu này phân tích cụ thể các trường hợp **True Positive (TP)**, **False Positive (FP)** và **False Negative (FN)** trên 4 nhóm năng lực chính của hệ thống **IELTS Writing Analyzer**: Ngữ pháp (Grammar), Từ vựng (Lexical), Mạch lạc & Liên kết (Coherence), và Đáp ứng yêu cầu đề bài (Task Response).

---

## 1. Module 2 — Grammar Detection

### True Positive (TP)
- **Câu ví dụ (`G01`):** `"The government play a crucial role in protecting the environment."`
  - **Hệ thống bắt lỗi:** `subject_verb_agreement` — gợi ý `plays`.
  - **Nguyên nhân đúng:** Bộ phân tích phụ thuộc spaCy gán `government` có `dep_ == "nsubj"`, `tag_ == "NN"` (số ít, ngôi 3) và động từ gốc `play` có `tag_ == "VBP"`. Quy tắc `_check_subject_verb_agreement` phát hiện sự bất tương hợp chính xác.
- **Câu ví dụ (`G05`):** `"It takes a hour to commute across the downtown area."`
  - **Hệ thống bắt lỗi:** `article_error` — gợi ý `an hour`.
  - **Nguyên nhân đúng:** Danh sách ngoại lệ ngữ âm `AN_EXCEPTIONS_PREFIX` chứa `"hour"` (âm `h` câm) nên `_needs_an("hour")` trả về `True`.

### False Positive (FP)
- **Hiện tượng điển hình:** Danh từ đếm được số ít đứng ở vị trí tân ngữ/bổ ngữ nhưng thực tế là **danh từ trừu tượng không đếm được chưa có trong `UNCOUNTABLE_NOUNS`** (ví dụ: `"reduce expenditure"`, `"improve productivity"`, `"encourage innovation"`).
  - **Nguyên nhân:** Quy tắc thiếu mạo từ trong `_check_articles` kiểm tra `tok.tag_ == "NN"` và `tok.dep_ in {"attr", "dobj"}` rồi đối chiếu `UNCOUNTABLE_NOUNS`. Khi một danh từ học thuật không đếm được chưa nằm trong tập hard-code, hệ thống có thể cảnh báo sai `"Missing article before singular countable noun"`.
  - **Hướng cải thiện:** Mở rộng từ điển danh từ không đếm được dựa trên dữ liệu corpus (hoặc kiểm tra xác suất xuất hiện không mạo từ từ BNC/COCA/Wikipedia) hoặc hạ mức cảnh báo thành *suggestion* nhẹ.
- **Hiện tượng thứ hai:** Câu chứa mốc thời gian quá khứ nhưng mệnh đề chính dùng thì hiện tại để diễn đạt sự thật/xu hướng tổng quát hoặc báo cáo biểu đồ (ví dụ: `"The chart illustrates ... between 2010 and 2022"`).
  - **Nguyên nhân:** Quy tắc `_check_tense` quét regex `\bin\s+(?:19\d{2}|20[0-1]\d|202[0-5])\b` ở cấp câu. Trong bài Task 1, động từ báo cáo chính (`illustrates`, `shows`) hoàn toàn đúng khi ở thì hiện tại dù có cụm năm quá khứ.
  - **Hướng cải thiện:** Loại trừ các động từ báo cáo Task 1 (`show`, `illustrate`, `compare`, `present`) khỏi quy tắc bắt lỗi quá khứ theo mốc thời gian.

### False Negative (FN)
- **Hiện tượng điển hình:** Lỗi **giới từ ngoài danh sách 19 mẫu** trong `PREPOSITION_PATTERNS` (ví dụ: `"suffer from"` viết nhầm thành `"suffer of"`, `"comply with"` viết nhầm thành `"comply to"`).
  - **Nguyên nhân:** Bộ kiểm tra giới từ dùng danh sách regex cố định; các collocation ít gặp hơn sẽ bị bỏ sót.
  - **Hướng cải thiện:** Kết hợp mô hình ngôn ngữ/tích hợp tùy chọn **LanguageTool** (`use_languagetool=True`) hoặc fine-tune một mô hình GEC nhẹ (ví dụ T5-small/GECToR) cho lỗi giới từ và thì phức tạp.
- **Hiện tượng thứ hai:** Câu dài có *comma splice* nhưng **dài dưới 45 từ** (ví dụ: `"Cities are growing rapidly, public transport cannot keep up."`).
  - **Nguyên nhân:** Quy tắc run-on trong `_check_sentence_structure` chỉ kích hoạt khi `len(alpha_tokens) > 45` để tránh báo nhầm trên các câu ghép ngắn có mệnh đề độc lập.
  - **Hướng cải thiện:** Kiểm tra trực tiếp sự vắng mặt của liên từ đẳng lập (`and`, `but`, `so`, `yet`) và đại từ quan hệ quanh dấu phẩy giữa hai cặp `nsubj + finite verb` độc lập thay vì phụ thuộc hoàn toàn vào ngưỡng độ dài 45 từ.

---

## 2. Module 1 — Lexical Resource

### True Positive (TP)
- Trong bài luận Band 4.0–4.5 (`E02`, `E03`), hệ thống phát hiện đúng các từ nội dung bị lặp nhiều lần như `"people"`, `"good"`, `"city"` (≥ 3 lần) và gợi ý các từ đồng nghĩa học thuật phù hợp (`individuals`, `beneficial`, `metropolitan`) thông qua WordNet kết hợp `_FALLBACK_SYNONYMS`.

### False Positive (FP)
- **Từ khóa chủ đề bắt buộc bị đánh dấu lặp:** Ở các bài Band 7.5–8.5 viết đúng đề bài (ví dụ chủ đề *renewable energy* hoặc *climate change*), các danh từ thuật ngữ cốt lõi (`energy`, `carbon`, `education`) xuất hiện 3–4 lần là tự nhiên, nhưng vẫn bị đưa vào `repeated_words` và bị trừ nhẹ trong `_score_lexical` (`0.18 * repeated_word_count`).
  - **Hướng cải thiện:** Giảm phạt hoặc loại trừ các từ trùng với `prompt_keywords` của đề bài khỏi phép tính lặp từ.

### False Negative (FN)
- **Dạng từ học thuật không phải headword chuẩn hoặc biến thể ghép:** `awl.json` chứa tập headwords của Coxhead AWL; nếu spaCy lemmatize khác quy ước (ví dụ danh từ hóa/tính từ hóa như `"globalization"`, `"sustainability"`, `"decarbonization"`), từ có thể không được tính vào `academic_word_count` (dù vẫn được bắt một phần nhờ quy tắc `len(lemma) >= 8` trong `advanced_word_count`).
  - **Hướng cải thiện:** Bổ sung đầy đủ *word families* của AWL (thay vì chỉ headword) và đối chiếu thêm CEFR/C1–C2 word list.

---

## 3. Module 4 — Coherence & Cohesion

### True Positive (TP)
- Hệ thống phát hiện tốt sự thiếu hụt từ nối (`low_linking`) và cấu trúc đoạn đơn (`short_paragraphs`) đối với bài viết ngắn/rời rạc không chia đoạn, đồng thời đánh giá cao sự đa dạng các nhóm liên kết (`addition`, `contrast`, `cause_effect`, `example`, `sequence_conclusion`) ở bài Band 7.0+.

### False Positive (FP)
- **Cảnh báo `topic_shift` giả giữa câu kết luận và câu ví dụ cụ thể:** Khi hai câu kề nhau chuyển từ lập luận trừu tượng sang ví dụ cụ thể (hoặc mở đầu đoạn mới), độ tương đồng TF-IDF cosine (vốn dựa trên trùng lặp từ vựng bề mặt) có thể rơi dưới ngưỡng `0.15`, gây cảnh báo `topic_shift` dù mạch ý hoàn toàn logic.
  - **Hướng cải thiện:** Sử dụng Sentence-BERT (`all-MiniLM-L6-v2`) làm mặc định thay vì TF-IDF để nắm bắt ngữ nghĩa tương đương, và chỉ cảnh báo `topic_shift` giữa hai câu **nằm trong cùng một đoạn văn**.

### False Negative (FN)
- **Lạm dụng từ nối cơ học (*mechanical linking*):** Một bài viết chèn `"Firstly"`, `"Moreover"`, `"However"`, `"Therefore"` ở đầu mọi câu dù logic giữa các câu không tương ứng vẫn nhận điểm `linking_category_count` cao.
  - **Hướng cải thiện:** Phân tích độ hợp lý của liên từ bằng mô hình NLI/LLM nhẹ hoặc phạt khi tỷ lệ `linking_word_count / total_sentences` vượt ngưỡng tự nhiên (ví dụ > 0.7).

---

## 4. Module 5 — Task Response

### True Positive (TP)
- Hai bài lạc đề có chủ đích (`E04`: đề biến đổi khí hậu nhưng viết về bóng đá; `E12`: đề học trực tuyến nhưng viết về nấu ăn/du lịch) có cả `prompt_essay_similarity` và `keyword_coverage_ratio` thấp, kích hoạt chính xác cảnh báo `off_topic_warning` và bị giới hạn điểm TR.

### False Positive (FP)
- **Bài viết sử dụng paraphrase tốt nhưng ít lặp từ khóa gốc của đề:** Nếu thí sinh Band 8.0+ thay thế hoàn toàn từ khóa trong đề (ví dụ *university* → *tertiary institution*, *free* → *subsidized/zero-tuition*), `keyword_coverage_ratio` có thể thấp hơn thực tế. Với mô hình TF-IDF (khi fallback ngoại tuyến), điểm `prompt_essay_similarity` cũng có thể giảm đáng kể, dẫn tới cảnh báo oan.
  - **Hướng cải thiện:** Ưu tiên Sentence-BERT embedding (ít nhạy với paraphrase) và hạ trọng số của phép so khớp từ khóa chính xác khi độ tương đồng ngữ nghĩa SBERT cao (`>= 0.55`).

### False Negative (FN)
- **Bài viết dùng đúng từ khóa nhưng trả lời thiếu một vế của câu hỏi:** Ví dụ đề bài dạng *"Discuss both views and give your opinion"* nhưng thí sinh chỉ bàn luận một mặt. Vì ngữ nghĩa và từ khóa vẫn bám sát chủ đề nên `prompt_essay_similarity` vẫn cao.
  - **Hướng cải thiện:** Bổ sung bộ phân loại dạng câu hỏi Task 2 (Opinion / Discussion / Two-part / Advantage-Disadvantage) và kiểm tra riêng sự hiện diện của từng vế trong các đoạn thân bài.
