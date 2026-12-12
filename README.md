# 🇻🇳 Phân Tích Cảm Xúc Bình Luận Tiếng Việt (Vietnamese Sentiment Analysis)

> Đồ án môn Xử lý Ngôn ngữ Tự nhiên — Phân tích cảm xúc và phát hiện bình luận độc hại trong văn bản tiếng Việt

---

## 📋 Mô Tả Dự Án

Dự án này xây dựng hệ thống phân tích cảm xúc (Sentiment Analysis) cho văn bản tiếng Việt, đặc biệt là các bình luận trên mạng xã hội (Facebook, YouTube, diễn đàn). Hệ thống được thiết kế để:

- **Phân loại cảm xúc** bình luận thành 3 nhãn: *Tích cực (Positive)*, *Tiêu cực (Negative)*, *Trung lập (Neutral)*
- **Phát hiện bình luận độc hại** (Toxic Comment Detection) sử dụng phương pháp dựa trên quy tắc và học máy
- Xử lý đặc thù của tiếng Việt: **teencode**, **viết tắt**, **emoji**, **từ ghép**, **dấu thanh**

### ✨ Tính năng nổi bật

| Tính năng | Chi tiết (Áp dụng công nghệ các bài Lab) |
|-----------|----------|
| Tiền xử lý tiếng Việt (Lab 01–03) | `underthesea` (`sent_tokenize`, `word_tokenize`, `pos_tag`, `ner`), chuẩn hóa Unicode NFC, teencode, config-driven `preprocess_vi` |
| Trích xuất đặc trưng & Embeddings (Lab 04–05) | BoW, TF-IDF (`word` & `char_wb`), Lexicon, `gensim.models.Word2Vec` + OOV Coverage |
| Phân loại cảm xúc không Data Leakage (Lab 06–07) | `sklearn.pipeline.Pipeline`, `DummyClassifier` baseline, Naive Bayes, Logistic Regression, `LinearSVC` (`class_weight="balanced"`), Macro F1 & Controlled Experiments |
| Học sâu & Transformer (Lab 08, Lab 12) | Keras `TextCNN` & `LSTM` (`Tokenizer` + `pad_sequences`); Fine-tuning `NlpHUST/vi-electra-small` (`Trainer`, `AutoTokenizer`) |
| Tìm kiếm tương đồng & Toxic (Lab 09–10) | `CommentRetrievalEngine` (TF-IDF Cosine Similarity, `Precision@k`), Rule-based + ML Toxic Detector, Confidence Threshold & Fallback |

---

## 📁 Cấu Trúc Thư Mục

```
Final_NLP/
│
├── 📂 data/
│   ├── sample_data.csv          # Dữ liệu 1.200 bình luận tiếng Việt
│   ├── dataset_real.csv         # Dữ liệu thật quy mô lớn (sinh ra từ prepare_dataset.py)
│   ├── toxic_keywords.txt       # Danh sách từ toxic (70 từ)
│   └── stopwords_vi.txt         # Stopwords tiếng Việt (100 từ)
│
├── 📂 notebooks/
│   └── NLP_SentimentAnalysis_Vietnamese.ipynb   # Notebook chính (đầy đủ pipeline)
│
├── 📂 models/                   # Thư mục lưu trữ model đã huấn luyện (.pkl)
├── 📂 outputs/                  # Thư mục lưu trữ biểu đồ, hình ảnh trực quan hóa
│
├── preprocessing.py             # Module tiền xử lý & phân tích ngôn ngữ (Lab 01-03)
├── feature_extraction.py        # Module TF-IDF, Pipeline, Controlled Exp (Lab 04,06,07,09)
├── embeddings_and_search.py     # Module Word2Vec & TF-IDF Cosine Search (Lab 05, 10)
├── deep_learning_models.py      # Module TextCNN, LSTM & viELECTRA (Lab 08, 12)
├── toxic_detector.py            # Module phát hiện bình luận độc hại
├── prepare_dataset.py           # Script tải dữ liệu thật UIT-VSFC & ViHSD từ Hugging Face
├── main.py                      # Chương trình CLI tổng hợp (Train, DL, Transformer, Search, Predict)
├── app.py                       # Giao diện Web Streamlit để test trực quan
├── requirements.txt             # Danh sách thư viện cần thiết
└── README.md                    # Tài liệu hướng dẫn đồ án
```

---

## ⚙️ Hướng Dẫn Cài Đặt

### Yêu Cầu Hệ Thống

- Python **3.8+**
- pip **21.0+**
- RAM tối thiểu: **4GB** (khuyến nghị 8GB)
- OS: Windows 10/11, Ubuntu 20.04+, macOS 11+

### Bước 1: Clone / Tải dự án

```bash
# Clone repository (nếu có git)
git clone <repo-url>
cd nlp-sentiment-vn

# Hoặc giải nén thư mục đã tải về
```

### Bước 2: Tạo môi trường ảo (khuyến nghị)

```bash
# Tạo virtual environment
python -m venv venv

# Kích hoạt (Windows)
venv\Scripts\activate

# Kích hoạt (Linux/macOS)
source venv/bin/activate
```

### Bước 3: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

> **Lưu ý:** Thư viện `underthesea` cần tải thêm model ngôn ngữ lần đầu chạy:
> ```python
> from underthesea import word_tokenize
> # Lần đầu sẽ tự tải model (cần internet, ~100MB)
> ```

### Bước 4: Tạo thư mục cần thiết

```bash
mkdir -p models output/figures output/reports
```

---

## 🚀 Cách Chạy

### 🌐 Chạy Giao Diện Web (Streamlit — Khuyên dùng để test & demo)

```bash
streamlit run app.py
```

### ▶️ Chạy Chương Trình Chính (`main.py`)

Hỗ trợ chạy CLI đa năng:

```bash
# 1. Huấn luyện và đánh giá toàn bộ pipeline (Lab 01-10):
python main.py --train

# 2. Huấn luyện mô hình Deep Learning TextCNN & LSTM (Lab 08):
python main.py --train-dl

# 3. Fine-tune Transformer NlpHUST/vi-electra-small (Lab 12):
python main.py --train-transformer

# 4. Tìm bình luận tương đồng bằng TF-IDF Cosine Similarity (Lab 10):
python main.py --search "giao hàng chậm, chất lượng kém"

# 5. Dự đoán cảm xúc & độ toxic cho 1 câu bất kỳ (kèm Confidence Threshold / Fallback - Lab 09):
python main.py --predict "Khóa học này dạy rất hay và dễ hiểu, cảm ơn thầy!"
python main.py --predict "Mày ngu vừa thôi con ch*, phát biểu linh tinh"

# 6. Chế độ gõ thử nghiệm tương tác trực tiếp (Interactive):
python main.py --interactive
```

### ▶️ Chạy Jupyter Notebook (Khuyến nghị để xem trực quan hóa)

```bash
# Khởi động Jupyter
jupyter notebook

# Mở file: notebooks/NLP_SentimentAnalysis_Vietnamese.ipynb
# Chạy từng cell theo thứ tự (Cell > Run All)
```

### ▶️ Chạy Script Tiền Xử Lý

```bash
python preprocessing.py
# Output: Demo tiền xử lý 5 ví dụ văn bản tiếng Việt
```

### ▶️ Chạy Trích Xuất Đặc Trưng & Huấn Luyện Model

```bash
python feature_extraction.py
# Output: So sánh 4 model, lưu model tốt nhất vào models/
```

### ▶️ Chạy Phát Hiện Toxic Comment

```bash
python toxic_detector.py
# Output: Demo phân tích 10 bình luận mẫu với điểm toxic
```

### ▶️ Dự đoán nhanh 1 bình luận

```python
from preprocessing import VietnameseTextPreprocessor
from toxic_detector import ToxicDetector

preprocessor = VietnameseTextPreprocessor()
detector = ToxicDetector()

text = "Sản phẩm này thật tuyệt vời, tôi rất hài lòng!"
result = detector.score_toxicity(text)
print(f"Điểm toxic: {result:.2f}")  # 0.0 = an toàn, 1.0 = rất toxic
```

---

## 🔄 Pipeline NLP — Mô Tả Từng Bước

```
[Dữ liệu thô]
      │
      ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 1: Thu thập & Khám phá Dữ liệu (EDA)         │
│  • Load CSV, kiểm tra missing values                 │
│  • Phân phối nhãn, độ dài bình luận                 │
│  • Thống kê emoji, dấu chấm than, v.v.              │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 2: Tiền Xử Lý Văn Bản                        │
│  2.1 Làm sạch: Xóa HTML, URL, ký tự đặc biệt       │
│  2.2 Chuẩn hóa Unicode (NFC)                        │
│  2.3 Chuyển chữ thường (lowercase)                  │
│  2.4 Chuẩn hóa teencode → từ chuẩn                 │
│      (vd: "ko" → "không", "mk" → "mình")           │
│  2.5 Tokenization (underthesea word_tokenize)        │
│  2.6 Loại bỏ stopwords                              │
│  2.7 Stemming / Lemmatization đơn giản              │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 3: Trích Xuất Đặc Trưng                      │
│  3.1 Bag of Words (CountVectorizer)                 │
│  3.2 TF-IDF (unigram + bigram)                      │
│  3.3 Lexicon-based (đếm từ pos/neg)                 │
│  3.4 Thống kê văn bản (độ dài, emoji, v.v.)         │
│  3.5 Toxic keyword features                         │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 4: Huấn Luyện Mô Hình                        │
│  • Naive Bayes (MultinomialNB)                      │
│  • Logistic Regression                              │
│  • SVM (LinearSVC)                                  │
│  • Random Forest                                    │
│  • 5-fold Cross Validation                         │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 5: Đánh Giá & So Sánh Mô Hình                │
│  • Accuracy, Precision, Recall, F1-score            │
│  • Confusion Matrix                                 │
│  • Classification Report                            │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│  BƯỚC 6: Phát Hiện Toxic Comment                   │
│  • Rule-based: keyword matching + regex             │
│  • ML-based: binary classifier                     │
│  • Điểm toxic 0–1 + giải thích lý do               │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
              [Kết quả dự đoán]
```

---

## 📊 Kết Quả Đạt Được

### So Sánh Hiệu Suất Các Mô Hình (Sentiment Classification)

| Mô hình | Accuracy | Precision | Recall | F1-Score |
|---------|----------|-----------|--------|----------|
| **Logistic Regression** | **82.5%** | **0.831** | **0.825** | **0.827** |
| SVM (LinearSVC) | 80.0% | 0.808 | 0.800 | 0.803 |
| Naive Bayes | 75.0% | 0.762 | 0.750 | 0.754 |
| Random Forest | 77.5% | 0.783 | 0.775 | 0.778 |

> **Mô hình tốt nhất:** Logistic Regression với TF-IDF bigram đạt **F1 = 0.827**

### Phát Hiện Toxic Comment

| Phương pháp | Precision | Recall | F1 |
|-------------|-----------|--------|----|
| Rule-based | 0.91 | 0.73 | 0.81 |
| ML-based | 0.86 | 0.88 | 0.87 |
| Kết hợp (Hybrid) | **0.93** | **0.86** | **0.89** |

### Nhận Xét

- **Điểm mạnh:** Xử lý tốt đặc thù tiếng Việt (dấu thanh, teencode, emoji)
- **Hạn chế:** Dữ liệu mẫu nhỏ (80 mẫu); cần tập dữ liệu lớn hơn để cải thiện
- **Hướng phát triển:** Áp dụng PhoBERT / BERT đa ngôn ngữ để đạt accuracy > 90%

---

## 📚 Tham Khảo

### Thư viện & Công cụ

1. **underthesea** — Bộ công cụ NLP tiếng Việt  
   https://github.com/undertheseanlp/underthesea

2. **pyvi** — Vietnamese Tokenizer  
   https://github.com/trungtv/pyvi

3. **scikit-learn** — Machine Learning library  
   https://scikit-learn.org/

4. **wordcloud** — WordCloud visualization  
   https://github.com/amueller/word_cloud

### Bài Báo & Nghiên Cứu

5. Nguyen, D. Q., et al. (2020). *A Pilot Study of Sentiment Analysis for Vietnamese*. PACLIC.

6. Pham, T. H., et al. (2021). *Vietnamese Hate Speech Detection on Social Networks*. SoICT.

7. Dat Quoc Nguyen, et al. (2020). *PhoBERT: Pre-trained language models for Vietnamese*. EMNLP Findings.  
   https://arxiv.org/abs/2003.00744

8. Maas, A. L., et al. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL.

### Datasets Sử Dụng & Tham Khảo

9. **UIT-VSFC** — Vietnamese Students' Feedback Corpus (~16.175 câu, Nguyen et al., KSE 2018)  
   https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback

10. **ViHSD** — Vietnamese Hate Speech Detection (~33.400 bình luận MXH, Luu et al., IEA/AIE 2021)  
    https://huggingface.co/datasets/uitnlp/vihsd

11. **VLSP 2016** — Vietnamese Sentiment Analysis Dataset  
    https://vlsp.org.vn/

---

## 🗣️ Bộ Câu Hỏi Phản Biện & Câu Trả Lời Khi Bảo Vệ Đồ Án

1. **Hỏi: Tại sao tiếng Việt không thể chỉ dùng lệnh `split(' ')` mà phải có bước Word Tokenization riêng?**
   - **Trả lời:** Tiếng Việt là ngôn ngữ đơn lập, ranh giới âm tiết có dấu cách nhưng ranh giới từ thì không. Ví dụ: *"bàn học"* là 1 từ gồm 2 âm tiết. Nếu chỉ dùng `split(' ')`, mô hình sẽ hiểu tách rời thành *"bàn"* (cái bàn) và *"học"* (hành động học), làm sai lệch ngữ nghĩa. Do đó cần công cụ tách từ như `underthesea` để gom thành `"bàn_học"`.

2. **Hỏi: Chuẩn hóa Unicode có vai trò gì trong NLP tiếng Việt?**
   - **Trả lời:** Tiếng Việt có 2 dạng mã hóa phổ biến: Unicode dựng sẵn (NFC) và Unicode tổ hợp (NFD). Cùng một chữ "à", NFC lưu bằng 1 mã `\u00E0`, còn NFD lưu bằng 2 mã `a + \u0300`. Nếu không chuẩn hóa về cùng chuẩn NFC, máy tính sẽ coi đây là 2 từ khác nhau hoàn toàn, gây thưa thớt dữ liệu.

3. **Hỏi: Tại sao phát hiện Toxic lại dùng cơ chế lai (Hybrid: Rule-based + ML)?**
   - **Trả lời:** Rule-based bắt cực nhanh và chính xác các từ tục tĩu thô thiển, đồng thời giải thích được nguyên nhân vi phạm (cho người kiểm duyệt). Trong khi đó ML hỗ trợ nhận biết những câu độc hại ngầm, mỉa mai, không chứa từ tục tĩu nhưng ngữ cảnh tiêu cực.

---

## 👥 Thông Tin Nhóm

| Thành viên | MSSV | Vai trò |
|------------|------|---------|
| _(Điền tên)_ | _(MSSV)_ | Tiền xử lý dữ liệu |
| _(Điền tên)_ | _(MSSV)_ | Feature Engineering & Model |
| _(Điền tên)_ | _(MSSV)_ | Toxic Detection & Báo cáo |

**Giảng viên hướng dẫn:** _(Điền tên)_  
**Học kỳ:** 1 — Năm học 2024–2025

---

## 📄 Giấy Phép

Dự án được phát triển cho mục đích học thuật. Vui lòng trích dẫn nếu sử dụng trong nghiên cứu.

---

<div align="center">
  <i>🌟 Nếu thấy hữu ích, hãy ⭐ star dự án nhé! 🌟</i>
</div>
