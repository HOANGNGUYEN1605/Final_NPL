"""
Module trích xuất đặc trưng và huấn luyện mô hình phân tích cảm xúc tiếng Việt.

Tác giả: NLP Sentiment Analysis Project
Mô tả:
    - Phần 1: Trích xuất đặc trưng (BoW, TF-IDF, N-gram, Lexicon, Toxic, Thống kê)
    - Phần 2: Huấn luyện và đánh giá mô hình (Naive Bayes, Logistic Regression, SVM, Random Forest)
"""

import os
import re
import sys
import json
import pickle
import logging
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# Scikit-learn – bắt buộc
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Scipy để ghép ma trận thưa
try:
    from scipy.sparse import hstack, csr_matrix
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[WARN] scipy không khả dụng – một số tính năng ghép đặc trưng có thể bị giới hạn.")

# Joblib để lưu/tải model nhanh hơn pickle thuần
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    print("[WARN] joblib không khả dụng – sẽ dùng pickle để lưu model.")

# Emoji để đếm emoji trong văn bản
try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False

# Matplotlib / Seaborn để vẽ biểu đồ (không bắt buộc)
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

# ==================================================================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==================================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TOXIC_KEYWORDS_FILE = DATA_DIR / "toxic_keywords.txt"
STOPWORDS_FILE = DATA_DIR / "stopwords_vi.txt"

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ==================================================================================
# HÀM TIỆN ÍCH – TẢI DỮ LIỆU PHỤ TRỢ
# ==================================================================================

def load_toxic_keywords(filepath=TOXIC_KEYWORDS_FILE):
    """Tải danh sách từ toxic từ file text, mỗi dòng một từ."""
    keywords = set()
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    keywords.add(word)
        logger.info(f"Đã tải {len(keywords)} từ toxic từ {filepath}")
    except FileNotFoundError:
        logger.warning(f"Không tìm thấy file toxic keywords: {filepath}. Dùng danh sách mặc định.")
        # Danh sách dự phòng tối thiểu
        keywords = {
            "ngu", "xấu", "tệ", "dốt", "ghét", "chán", "tồi", "kém",
            "thất bại", "vô dụng", "rác", "lừa đảo", "giả mạo"
        }
    return keywords


def load_stopwords(filepath=STOPWORDS_FILE):
    """Tải danh sách stopwords tiếng Việt từ file text."""
    stopwords = set()
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    stopwords.add(word)
        logger.info(f"Đã tải {len(stopwords)} stopwords từ {filepath}")
    except FileNotFoundError:
        logger.warning(f"Không tìm thấy file stopwords: {filepath}. Dùng danh sách mặc định.")
        stopwords = {
            "và", "của", "là", "có", "được", "không", "trong", "với",
            "để", "cho", "từ", "này", "đó", "các", "những", "một",
            "như", "cũng", "đã", "sẽ", "đang", "về", "theo", "bởi",
            "ra", "vào", "lên", "xuống", "nên", "hay", "hoặc", "nhưng"
        }
    return stopwords


def _count_emoji(text: str) -> int:
    """Đếm số lượng emoji trong văn bản."""
    if EMOJI_AVAILABLE:
        return sum(1 for ch in text if ch in emoji.EMOJI_DATA)
    # Fallback: dùng regex dải Unicode emoji phổ biến
    pattern = re.compile(
        "[\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251]+",
        flags=re.UNICODE
    )
    return len(pattern.findall(text))


# ==================================================================================
# PHẦN 1 – TRÍCH XUẤT ĐẶC TRƯNG (FeatureExtractor)
# ==================================================================================

class FeatureExtractor:
    """
    Lớp trích xuất đặc trưng đa dạng từ văn bản tiếng Việt.

    Các loại đặc trưng:
        - Bag of Words (BoW) – CountVectorizer
        - TF-IDF với unigram và bigram
        - N-gram (bigram, trigram) thuần
        - Lexicon-based (đếm từ tích cực / tiêu cực)
        - Toxic keyword ratio
        - Thống kê văn bản (độ dài, emoji, dấu chấm than, v.v.)

    Sử dụng:
        fe = FeatureExtractor()
        X_train = fe.fit_transform(texts_train)
        X_test  = fe.transform(texts_test)
    """

    def __init__(
        self,
        use_bow: bool = True,
        use_tfidf: bool = True,
        use_ngram: bool = True,
        use_lexicon: bool = True,
        use_toxic: bool = True,
        use_stats: bool = True,
        bow_max_features: int = 5000,
        tfidf_max_features: int = 5000,
        ngram_range=(1, 3),
        min_df: int = 1,
        positive_words: set = None,
        negative_words: set = None,
        toxic_keywords: set = None,
    ):
        """
        Khởi tạo FeatureExtractor.

        Args:
            use_bow: Có dùng Bag of Words không.
            use_tfidf: Có dùng TF-IDF không.
            use_ngram: Có dùng N-gram bổ sung không.
            use_lexicon: Có dùng lexicon-based features không.
            use_toxic: Có dùng toxic keyword features không.
            use_stats: Có dùng thống kê văn bản không.
            bow_max_features: Số đặc trưng tối đa cho BoW.
            tfidf_max_features: Số đặc trưng tối đa cho TF-IDF.
            ngram_range: Khoảng n-gram (vd: (2, 3)).
            min_df: Tần suất tối thiểu để đưa vào từ điển.
            positive_words: Tập từ tích cực (nếu None sẽ dùng danh sách mặc định).
            negative_words: Tập từ tiêu cực (nếu None sẽ dùng danh sách mặc định).
            toxic_keywords: Tập từ toxic (nếu None tải từ file).
        """
        self.use_bow = use_bow
        self.use_tfidf = use_tfidf
        self.use_ngram = use_ngram
        self.use_lexicon = use_lexicon
        self.use_toxic = use_toxic
        self.use_stats = use_stats
        self.bow_max_features = bow_max_features
        self.tfidf_max_features = tfidf_max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self._fitted = False

        # ---- Từ điển cảm xúc ----
        self.positive_words = positive_words or {
            "tốt", "hay", "đẹp", "tuyệt", "xuất sắc", "thích", "yêu", "vui",
            "hạnh phúc", "tuyệt vời", "hoàn hảo", "ổn", "được", "ngon",
            "giỏi", "nhanh", "chuyên nghiệp", "hài lòng", "cảm ơn", "ủng hộ",
            "thành công", "tiện lợi", "dễ dùng", "hiệu quả", "sáng tạo",
            "đáng mua", "chất lượng", "xịn", "mạnh", "thú vị", "great",
            "good", "nice", "love", "awesome", "perfect", "cool", "amazing"
        }
        self.negative_words = negative_words or {
            "xấu", "tệ", "kém", "thất vọng", "dở", "chán", "buồn", "tức",
            "ghét", "tồi", "ngu", "dốt", "lừa đảo", "giả", "rác", "phí",
            "chậm", "hỏng", "lỗi", "khó chịu", "bực bội", "cáu", "phẫn nộ",
            "không hài lòng", "từ chối", "thất bại", "kém chất lượng",
            "bad", "poor", "terrible", "awful", "hate", "ugly", "fail",
            "worst", "boring", "disappointing", "useless"
        }

        # ---- Từ toxic ----
        self.toxic_keywords = toxic_keywords if toxic_keywords is not None else load_toxic_keywords()

        # ---- Vectorizer nội bộ ----
        self._bow_vectorizer = CountVectorizer(
            max_features=bow_max_features,
            ngram_range=(1, 1),
            min_df=min_df,
            strip_accents=None,
            analyzer="word",
        )
        self._tfidf_unigram = TfidfVectorizer(
            max_features=tfidf_max_features,
            ngram_range=(1, 1),
            min_df=min_df,
            sublinear_tf=True,
        )
        self._tfidf_bigram = TfidfVectorizer(
            max_features=tfidf_max_features // 2,
            ngram_range=(1, 2),
            min_df=min_df,
            sublinear_tf=True,
        )
        self._ngram_vectorizer = TfidfVectorizer(
            max_features=tfidf_max_features // 2,
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
        )

        # ---- Scaler cho features thủ công ----
        self._scaler = MinMaxScaler()

    # ------------------------------------------------------------------
    # Các hàm trích xuất đặc trưng thủ công
    # ------------------------------------------------------------------

    def _lexicon_features(self, texts):
        """
        Trích xuất đặc trưng dựa trên từ điển cảm xúc.
        Trả về mảng (n_samples, 4): [pos_count, neg_count, pos_ratio, neg_ratio]
        """
        rows = []
        for text in texts:
            tokens = text.lower().split()
            total = max(len(tokens), 1)
            pos_cnt = sum(1 for t in tokens if t in self.positive_words)
            neg_cnt = sum(1 for t in tokens if t in self.negative_words)
            rows.append([
                pos_cnt,
                neg_cnt,
                pos_cnt / total,
                neg_cnt / total,
            ])
        return np.array(rows, dtype=float)

    def _toxic_features(self, texts):
        """
        Trích xuất đặc trưng từ toxic keywords.
        Trả về mảng (n_samples, 3): [toxic_count, toxic_ratio, has_toxic]
        """
        rows = []
        for text in texts:
            tokens = text.lower().split()
            total = max(len(tokens), 1)
            toxic_cnt = sum(1 for t in tokens if t in self.toxic_keywords)
            rows.append([
                toxic_cnt,
                toxic_cnt / total,
                1 if toxic_cnt > 0 else 0,
            ])
        return np.array(rows, dtype=float)

    def _stat_features(self, texts):
        """
        Trích xuất đặc trưng thống kê văn bản.
        Trả về mảng (n_samples, 10):
            [char_len, word_count, unique_word_ratio,
             exclamation_count, question_count, ellipsis_count,
             uppercase_ratio, digit_ratio, emoji_count, avg_word_len]
        """
        rows = []
        for text in texts:
            char_len = len(text)
            words = text.split()
            word_count = len(words)
            unique_words = len(set(w.lower() for w in words))
            unique_ratio = unique_words / max(word_count, 1)
            exclamations = text.count("!")
            questions = text.count("?")
            ellipsis = text.count("...")
            upper_chars = sum(1 for c in text if c.isupper())
            digits = sum(1 for c in text if c.isdigit())
            upper_ratio = upper_chars / max(char_len, 1)
            digit_ratio = digits / max(char_len, 1)
            emoji_cnt = _count_emoji(text)
            avg_word_len = (
                sum(len(w) for w in words) / max(word_count, 1)
            )
            rows.append([
                char_len, word_count, unique_ratio,
                exclamations, questions, ellipsis,
                upper_ratio, digit_ratio, emoji_cnt, avg_word_len,
            ])
        return np.array(rows, dtype=float)

    # ------------------------------------------------------------------
    # fit_transform và transform
    # ------------------------------------------------------------------

    def fit_transform(self, texts):
        """
        Fit toàn bộ vectorizer trên tập train và trả về ma trận đặc trưng.

        Args:
            texts: list[str] – danh sách văn bản đã tiền xử lý.

        Returns:
            X: scipy.sparse matrix hoặc np.ndarray – ma trận đặc trưng.
        """
        logger.info("FeatureExtractor.fit_transform – bắt đầu...")
        parts = []

        # 1. Bag of Words
        if self.use_bow:
            X_bow = self._bow_vectorizer.fit_transform(texts)
            parts.append(X_bow)
            logger.info(f"  BoW: {X_bow.shape[1]} đặc trưng")

        # 2. TF-IDF unigram
        if self.use_tfidf:
            X_tfidf_uni = self._tfidf_unigram.fit_transform(texts)
            X_tfidf_bi = self._tfidf_bigram.fit_transform(texts)
            parts.append(X_tfidf_uni)
            parts.append(X_tfidf_bi)
            logger.info(f"  TF-IDF unigram: {X_tfidf_uni.shape[1]} đặc trưng")
            logger.info(f"  TF-IDF bigram:  {X_tfidf_bi.shape[1]} đặc trưng")

        # 3. N-gram bổ sung
        if self.use_ngram:
            X_ngram = self._ngram_vectorizer.fit_transform(texts)
            parts.append(X_ngram)
            logger.info(f"  N-gram {self.ngram_range}: {X_ngram.shape[1]} đặc trưng")

        # 4. Lexicon features
        if self.use_lexicon:
            lex = self._lexicon_features(texts)
            parts.append(csr_matrix(lex) if SCIPY_AVAILABLE else lex)
            logger.info(f"  Lexicon: {lex.shape[1]} đặc trưng")

        # 5. Toxic features
        if self.use_toxic:
            tox = self._toxic_features(texts)
            parts.append(csr_matrix(tox) if SCIPY_AVAILABLE else tox)
            logger.info(f"  Toxic: {tox.shape[1]} đặc trưng")

        # 6. Thống kê văn bản
        if self.use_stats:
            stats = self._stat_features(texts)
            stats_scaled = self._scaler.fit_transform(stats)
            parts.append(csr_matrix(stats_scaled) if SCIPY_AVAILABLE else stats_scaled)
            logger.info(f"  Stats: {stats.shape[1]} đặc trưng")

        self._fitted = True
        return self._combine(parts)

    def transform(self, texts):
        """
        Áp dụng vectorizer đã fit lên tập mới (validation / test).

        Args:
            texts: list[str] – danh sách văn bản đã tiền xử lý.

        Returns:
            X: scipy.sparse matrix hoặc np.ndarray – ma trận đặc trưng.
        """
        if not self._fitted:
            raise RuntimeError("Phải gọi fit_transform() trước khi gọi transform().")

        parts = []

        if self.use_bow:
            parts.append(self._bow_vectorizer.transform(texts))

        if self.use_tfidf:
            parts.append(self._tfidf_unigram.transform(texts))
            parts.append(self._tfidf_bigram.transform(texts))

        if self.use_ngram:
            parts.append(self._ngram_vectorizer.transform(texts))

        if self.use_lexicon:
            lex = self._lexicon_features(texts)
            parts.append(csr_matrix(lex) if SCIPY_AVAILABLE else lex)

        if self.use_toxic:
            tox = self._toxic_features(texts)
            parts.append(csr_matrix(tox) if SCIPY_AVAILABLE else tox)

        if self.use_stats:
            stats = self._stat_features(texts)
            stats_scaled = self._scaler.transform(stats)
            parts.append(csr_matrix(stats_scaled) if SCIPY_AVAILABLE else stats_scaled)

        return self._combine(parts)

    @staticmethod
    def _combine(parts):
        """Ghép các phần đặc trưng thành một ma trận duy nhất."""
        if not parts:
            raise ValueError("Không có đặc trưng nào được trích xuất.")
        if SCIPY_AVAILABLE:
            return hstack(parts, format="csr")
        else:
            # Fallback: chuyển tất cả sang dense rồi nối
            dense_parts = []
            for p in parts:
                dense_parts.append(p.toarray() if hasattr(p, "toarray") else p)
            return np.hstack(dense_parts)

    def get_feature_names(self):
        """Trả về danh sách tên đặc trưng (best-effort)."""
        names = []
        if self.use_bow:
            names += [f"bow_{n}" for n in self._bow_vectorizer.get_feature_names_out()]
        if self.use_tfidf:
            names += [f"tfidf_uni_{n}" for n in self._tfidf_unigram.get_feature_names_out()]
            names += [f"tfidf_bi_{n}" for n in self._tfidf_bigram.get_feature_names_out()]
        if self.use_ngram:
            names += [f"ngram_{n}" for n in self._ngram_vectorizer.get_feature_names_out()]
        if self.use_lexicon:
            names += ["lex_pos_count", "lex_neg_count", "lex_pos_ratio", "lex_neg_ratio"]
        if self.use_toxic:
            names += ["toxic_count", "toxic_ratio", "has_toxic"]
        if self.use_stats:
            names += [
                "stat_char_len", "stat_word_count", "stat_unique_ratio",
                "stat_exclamation", "stat_question", "stat_ellipsis",
                "stat_upper_ratio", "stat_digit_ratio", "stat_emoji_count",
                "stat_avg_word_len",
            ]
        return names


# ==================================================================================
# PHẦN 2 – HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH (SentimentClassifier)
# ==================================================================================

# Danh sách model được hỗ trợ
SUPPORTED_MODELS = {
    "naive_bayes": {
        "class": MultinomialNB,
        "params": {"alpha": 0.5},
        "description": "Naive Bayes (MultinomialNB)",
    },
    "logistic_regression": {
        "class": LogisticRegression,
        "params": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs", "multi_class": "auto"},
        "description": "Logistic Regression",
    },
    "svm": {
        "class": LinearSVC,
        "params": {"C": 1.0, "max_iter": 2000},
        "description": "SVM (LinearSVC)",
    },
    "random_forest": {
        "class": RandomForestClassifier,
        "params": {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
        "description": "Random Forest",
    },
}


class SentimentClassifier:
    """
    Lớp huấn luyện và đánh giá mô hình phân tích cảm xúc tiếng Việt.

    Hỗ trợ 4 thuật toán:
        - 'naive_bayes'       : MultinomialNB
        - 'logistic_regression': LogisticRegression
        - 'svm'               : LinearSVC
        - 'random_forest'     : RandomForestClassifier

    Sử dụng:
        clf = SentimentClassifier(model_type='logistic_regression')
        clf.train(X_train, y_train)
        metrics = clf.evaluate(X_test, y_test)
        preds   = clf.predict(X_new)
        clf.save(filepath)
    """

    def __init__(self, model_type: str = "logistic_regression", **model_kwargs):
        """
        Khởi tạo classifier.

        Args:
            model_type: Loại model ('naive_bayes', 'logistic_regression', 'svm', 'random_forest').
            **model_kwargs: Tham số tuỳ chỉnh ghi đè tham số mặc định của model.
        """
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(
                f"model_type='{model_type}' không hợp lệ. "
                f"Chọn một trong: {list(SUPPORTED_MODELS.keys())}"
            )
        self.model_type = model_type
        cfg = SUPPORTED_MODELS[model_type]
        params = {**cfg["params"], **model_kwargs}
        self.model = cfg["class"](**params)
        self.description = cfg["description"]
        self.label_encoder = LabelEncoder()
        self._trained = False
        self.classes_ = None

    def train(self, X_train, y_train):
        """
        Huấn luyện model trên tập train.

        Args:
            X_train: Ma trận đặc trưng (sparse hoặc dense).
            y_train: Nhãn (list hoặc array chuỗi/số nguyên).

        Returns:
            self
        """
        logger.info(f"Đang huấn luyện {self.description}...")
        y_encoded = self.label_encoder.fit_transform(y_train)
        self.classes_ = self.label_encoder.classes_

        # MultinomialNB yêu cầu dữ liệu không âm – nếu sparse có giá trị âm thì cắt về 0
        if self.model_type == "naive_bayes":
            X_train = self._ensure_non_negative(X_train)

        self.model.fit(X_train, y_encoded)
        self._trained = True
        logger.info(f"  Huấn luyện xong {self.description}. Classes: {self.classes_}")
        return self

    def predict(self, X):
        """
        Dự đoán nhãn cho tập dữ liệu mới.

        Args:
            X: Ma trận đặc trưng.

        Returns:
            y_pred: Mảng nhãn dạng chuỗi (đã giải mã từ LabelEncoder).
        """
        self._check_trained()
        if self.model_type == "naive_bayes":
            X = self._ensure_non_negative(X)
        y_pred_enc = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_pred_enc)

    def predict_proba(self, X):
        """
        Dự đoán xác suất (chỉ hỗ trợ model có predict_proba).

        Returns:
            Mảng (n_samples, n_classes) hoặc None nếu model không hỗ trợ.
        """
        self._check_trained()
        if hasattr(self.model, "predict_proba"):
            if self.model_type == "naive_bayes":
                X = self._ensure_non_negative(X)
            return self.model.predict_proba(X)
        else:
            logger.warning(f"{self.description} không hỗ trợ predict_proba.")
            return None

    def evaluate(self, X_test, y_test, verbose: bool = True):
        """
        Đánh giá model trên tập test.

        Args:
            X_test: Ma trận đặc trưng.
            y_test: Nhãn thực tế.
            verbose: In chi tiết ra màn hình nếu True.

        Returns:
            dict chứa: accuracy, precision, recall, f1, confusion_matrix,
                        classification_report, classes
        """
        self._check_trained()
        y_pred = self.predict(X_test)

        # Đảm bảo y_test là mảng chuỗi để so sánh đúng
        if not isinstance(y_test[0] if hasattr(y_test, "__getitem__") else next(iter(y_test)), str):
            y_test_str = self.label_encoder.inverse_transform(np.array(y_test))
        else:
            y_test_str = np.array(y_test)

        average = "weighted"
        metrics = {
            "model": self.description,
            "accuracy": accuracy_score(y_test_str, y_pred),
            "precision": precision_score(y_test_str, y_pred, average=average, zero_division=0),
            "recall": recall_score(y_test_str, y_pred, average=average, zero_division=0),
            "f1": f1_score(y_test_str, y_pred, average=average, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test_str, y_pred, labels=self.classes_),
            "classification_report": classification_report(y_test_str, y_pred, zero_division=0),
            "classes": self.classes_,
        }

        if verbose:
            print(f"\n{'='*55}")
            print(f"  KẾT QUẢ ĐÁNH GIÁ: {self.description}")
            print(f"{'='*55}")
            print(f"  Accuracy : {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall   : {metrics['recall']:.4f}")
            print(f"  F1-Score : {metrics['f1']:.4f}")
            print(f"\nClassification Report:\n{metrics['classification_report']}")
            print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")

        return metrics

    def cross_validate(self, X, y, cv: int = 5, scoring: str = "f1_weighted"):
        """
        Đánh giá model bằng cross-validation.

        Args:
            X: Ma trận đặc trưng toàn bộ.
            y: Nhãn toàn bộ.
            cv: Số fold.
            scoring: Metric để đánh giá.

        Returns:
            dict chứa scores (array) và mean_score, std_score.
        """
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes_ = self.label_encoder.classes_

        if self.model_type == "naive_bayes":
            X = self._ensure_non_negative(X)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(self.model, X, y_encoded, cv=skf, scoring=scoring, n_jobs=-1)
        return {
            "model": self.description,
            "cv_scores": scores,
            "mean_score": scores.mean(),
            "std_score": scores.std(),
        }

    def save(self, filepath=None):
        """
        Lưu model ra file .pkl trong thư mục models/.

        Args:
            filepath: Đường dẫn file (nếu None thì tự động tạo tên theo model_type).
        """
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_type}_model.pkl"
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model": self.model,
            "label_encoder": self.label_encoder,
            "model_type": self.model_type,
            "description": self.description,
            "classes": self.classes_,
        }

        if JOBLIB_AVAILABLE:
            joblib.dump(payload, filepath)
        else:
            with open(filepath, "wb") as f:
                pickle.dump(payload, f)

        logger.info(f"Đã lưu model '{self.description}' vào {filepath}")
        return filepath

    @classmethod
    def load(cls, filepath):
        """
        Tải model từ file .pkl.

        Args:
            filepath: Đường dẫn file .pkl.

        Returns:
            SentimentClassifier đã nạp model.
        """
        filepath = Path(filepath)
        if JOBLIB_AVAILABLE:
            payload = joblib.load(filepath)
        else:
            with open(filepath, "rb") as f:
                payload = pickle.load(f)

        instance = cls.__new__(cls)
        instance.model = payload["model"]
        instance.label_encoder = payload["label_encoder"]
        instance.model_type = payload["model_type"]
        instance.description = payload["description"]
        instance.classes_ = payload["classes"]
        instance._trained = True
        logger.info(f"Đã tải model '{instance.description}' từ {filepath}")
        return instance

    # ------------------------------------------------------------------
    # Phương thức nội bộ
    # ------------------------------------------------------------------

    def _check_trained(self):
        """Kiểm tra model đã được huấn luyện chưa."""
        if not self._trained:
            raise RuntimeError("Model chưa được huấn luyện. Hãy gọi train() trước.")

    @staticmethod
    def _ensure_non_negative(X):
        """Đảm bảo ma trận không có giá trị âm (cần thiết cho MultinomialNB)."""
        if SCIPY_AVAILABLE and hasattr(X, "data"):
            # Sparse matrix
            from scipy.sparse import csr_matrix as _csr
            X_csr = X.tocsr().copy()
            X_csr.data = np.maximum(X_csr.data, 0)
            return X_csr
        else:
            return np.maximum(X, 0)


# ==================================================================================
# HÀM SO SÁNH CÁC MODEL
# ==================================================================================

def compare_models(X, y, cv: int = 5, verbose: bool = True) -> pd.DataFrame:
    """
    So sánh tất cả các model được hỗ trợ bằng cross-validation.

    Args:
        X: Ma trận đặc trưng (toàn bộ dataset).
        y: Nhãn (toàn bộ dataset).
        cv: Số fold cross-validation.
        verbose: In chi tiết từng model nếu True.

    Returns:
        DataFrame với các cột:
            Model, Accuracy_CV_Mean, Accuracy_CV_Std,
            F1_CV_Mean, F1_CV_Std
        (sắp xếp giảm dần theo F1_CV_Mean)
    """
    logger.info(f"So sánh {len(SUPPORTED_MODELS)} model với {cv}-fold cross-validation...")
    results = []

    for model_key in SUPPORTED_MODELS:
        clf = SentimentClassifier(model_type=model_key)

        # Accuracy
        acc_res = clf.cross_validate(X, y, cv=cv, scoring="accuracy")
        # F1
        f1_res = clf.cross_validate(X, y, cv=cv, scoring="f1_weighted")

        row = {
            "Model": clf.description,
            "Accuracy_CV_Mean": round(acc_res["mean_score"], 4),
            "Accuracy_CV_Std": round(acc_res["std_score"], 4),
            "F1_CV_Mean": round(f1_res["mean_score"], 4),
            "F1_CV_Std": round(f1_res["std_score"], 4),
        }
        results.append(row)

        if verbose:
            print(
                f"  [{clf.description:35s}]  "
                f"Acc={row['Accuracy_CV_Mean']:.4f}±{row['Accuracy_CV_Std']:.4f}  "
                f"F1={row['F1_CV_Mean']:.4f}±{row['F1_CV_Std']:.4f}"
            )

    df = pd.DataFrame(results).sort_values("F1_CV_Mean", ascending=False).reset_index(drop=True)
    return df


def plot_confusion_matrix(cm, classes, title="Confusion Matrix", figsize=(7, 5)):
    """
    Vẽ confusion matrix dạng heatmap (yêu cầu matplotlib và seaborn).

    Args:
        cm: Ma trận confusion (numpy array).
        classes: Danh sách nhãn.
        title: Tiêu đề biểu đồ.
        figsize: Kích thước figure.
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib không khả dụng – bỏ qua vẽ biểu đồ.")
        return

    fig, ax = plt.subplots(figsize=figsize)
    if SEABORN_AVAILABLE:
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes, ax=ax
        )
    else:
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    ax.set_xlabel("Nhãn Dự Đoán")
    ax.set_ylabel("Nhãn Thực Tế")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_model_comparison(df: pd.DataFrame):
    """
    Vẽ biểu đồ cột so sánh các model (yêu cầu matplotlib).

    Args:
        df: DataFrame trả về từ compare_models().
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib không khả dụng – bỏ qua vẽ biểu đồ.")
        return

    x = np.arange(len(df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, df["Accuracy_CV_Mean"], width, label="Accuracy", color="steelblue")
    bars2 = ax.bar(x + width / 2, df["F1_CV_Mean"], width, label="F1-Score", color="coral")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("So sánh hiệu năng các mô hình (Cross-Validation)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)
    plt.tight_layout()
    plt.show()


# ==================================================================================
# PIPELINE HOÀN CHỈNH
# ==================================================================================

def run_full_pipeline(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "sentiment",
    test_size: float = 0.2,
    cv: int = 5,
    save_models: bool = True,
    best_model_type: str = None,
):
    """
    Chạy toàn bộ pipeline: trích xuất đặc trưng → huấn luyện → đánh giá.

    Args:
        df: DataFrame chứa dữ liệu.
        text_col: Tên cột văn bản.
        label_col: Tên cột nhãn.
        test_size: Tỉ lệ tập test.
        cv: Số fold cross-validation.
        save_models: Lưu model ra file .pkl nếu True.
        best_model_type: Nếu None thì so sánh và tự chọn model tốt nhất.

    Returns:
        dict chứa:
            feature_extractor, best_classifier, comparison_df, test_metrics
    """
    print("\n" + "=" * 60)
    print("  PIPELINE PHÂN TÍCH CẢM XÚC TIẾNG VIỆT")
    print("=" * 60)

    texts = df[text_col].fillna("").tolist()
    labels = df[label_col].tolist()

    # --- Trích xuất đặc trưng ---
    print("\n[1/4] Trích xuất đặc trưng...")
    fe = FeatureExtractor()
    X = fe.fit_transform(texts)
    print(f"       Ma trận đặc trưng: {X.shape}")

    # --- So sánh model bằng cross-validation ---
    print(f"\n[2/4] So sánh model ({cv}-fold CV)...")
    comparison_df = compare_models(X, labels, cv=cv)
    print("\nKết quả so sánh:")
    print(comparison_df.to_string(index=False))

    # --- Chọn model tốt nhất ---
    if best_model_type is None:
        # Tên model tốt nhất theo F1
        best_desc = comparison_df.iloc[0]["Model"]
        best_model_type = next(
            k for k, v in SUPPORTED_MODELS.items() if v["description"] == best_desc
        )
    print(f"\n       Model tốt nhất: {SUPPORTED_MODELS[best_model_type]['description']}")

    # --- Train/Test split ---
    print(f"\n[3/4] Train/Test split ({int((1-test_size)*100)}/{int(test_size*100)})...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )

    # Trích xuất đặc trưng riêng cho train/test
    fe2 = FeatureExtractor()
    X_train_feat = fe2.fit_transform(X_train)
    X_test_feat = fe2.transform(X_test)

    # --- Huấn luyện model tốt nhất ---
    print(f"\n[4/4] Huấn luyện và đánh giá {SUPPORTED_MODELS[best_model_type]['description']}...")
    best_clf = SentimentClassifier(model_type=best_model_type)
    best_clf.train(X_train_feat, y_train)
    test_metrics = best_clf.evaluate(X_test_feat, y_test)

    # --- Lưu model ---
    if save_models:
        print("\n[Lưu model]")
        # Lưu FeatureExtractor
        fe_path = MODELS_DIR / "feature_extractor.pkl"
        if JOBLIB_AVAILABLE:
            joblib.dump(fe2, fe_path)
        else:
            with open(fe_path, "wb") as f:
                pickle.dump(fe2, f)
        logger.info(f"Đã lưu FeatureExtractor vào {fe_path}")

        # Lưu tất cả model đã so sánh
        for mtype in SUPPORTED_MODELS:
            clf_save = SentimentClassifier(model_type=mtype)
            clf_save.train(X_train_feat, y_train)
            clf_save.save()

    # --- Vẽ biểu đồ ---
    if MATPLOTLIB_AVAILABLE:
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            test_metrics["classes"],
            title=f"Confusion Matrix – {best_clf.description}",
        )
        plot_model_comparison(comparison_df)

    return {
        "feature_extractor": fe2,
        "best_classifier": best_clf,
        "comparison_df": comparison_df,
        "test_metrics": test_metrics,
    }


# ==================================================================================
# PIPELINE KHÔNG RÒ RỈ DỮ LIỆU & THỰC NGHIỆM CÓ KIỂM SOÁT (LAB 06, 07, 09)
# ==================================================================================

def compare_pipelines(
    texts,
    y,
    cv: int = 5,
    ngram_range: tuple = (1, 2),
    analyzer: str = "word",
    max_features: int = 3000,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    So sánh các mô hình bằng scikit-learn Pipeline + StratifiedKFold (Lab 06/07/09).
    Việc đưa TfidfVectorizer vào Pipeline giúp fit riêng trên từng fold TRAIN,
    tránh hoàn toàn Data Leakage.
    """
    y_arr = np.asarray(y)
    texts_list = list(texts)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    candidates = [
        ("Dummy (Most Frequent)", DummyClassifier(strategy="most_frequent")),
        ("Multinomial Naive Bayes", MultinomialNB(alpha=0.5)),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("LinearSVC (Baseline)", LinearSVC(random_state=42)),
        ("LinearSVC (Balanced)", LinearSVC(class_weight="balanced", random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    rows = []
    for name, clf in candidates:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngram_range,
                max_features=max_features,
                sublinear_tf=True,
                norm="l2",
            )),
            ("clf", clf),
        ])
        acc_scores = cross_val_score(pipe, texts_list, y_arr, cv=skf, scoring="accuracy")
        f1_scores = cross_val_score(pipe, texts_list, y_arr, cv=skf, scoring="f1_macro")
        row = {
            "Model": name,
            "Accuracy_CV_Mean": round(float(acc_scores.mean()), 4),
            "Accuracy_CV_Std": round(float(acc_scores.std()), 4),
            "MacroF1_CV_Mean": round(float(f1_scores.mean()), 4),
            "MacroF1_CV_Std": round(float(f1_scores.std()), 4),
        }
        rows.append(row)
        if verbose:
            print(
                f"  [{name:25s}] Acc={row['Accuracy_CV_Mean']:.4f}±{row['Accuracy_CV_Std']:.4f} "
                f"| MacroF1={row['MacroF1_CV_Mean']:.4f}±{row['MacroF1_CV_Std']:.4f}"
            )

    return pd.DataFrame(rows).sort_values("MacroF1_CV_Mean", ascending=False).reset_index(drop=True)


def run_controlled_experiments(
    X_train_texts,
    y_train,
    X_test_texts,
    y_test,
    save_predictions_path: str = None,
) -> pd.DataFrame:
    """
    Thực nghiệm có kiểm soát (Controlled Experiment) theo Lab 07 & Lab 09:
    Giữ nguyên tập train/test split, thay đổi từng biến số (n-gram, analyzer, class_weight)
    và đánh giá trên Macro F1 để tránh Accuracy Trap.
    """
    experiments = [
        ("Exp1: Word Unigram (1,1) + LinearSVC", "word", (1, 1), None),
        ("Exp2: Word Uni+Bigram (1,2) + LinearSVC", "word", (1, 2), None),
        ("Exp3: Char_wb (2,5) + LogReg (Lab 09)", "char_wb", (2, 5), None),
        ("Exp4: Word (1,2) + LinearSVC Balanced", "word", (1, 2), "balanced"),
    ]

    results = []
    best_f1 = -1.0
    best_preds = None
    best_name = ""

    for name, analyzer, ngram_range, class_weight in experiments:
        if "LogReg" in name:
            clf = LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=42)
        else:
            clf = LinearSVC(class_weight=class_weight, random_state=42)

        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngram_range,
                max_features=5000,
                sublinear_tf=True,
            )),
            ("clf", clf),
        ])
        pipe.fit(X_train_texts, y_train)
        preds = pipe.predict(X_test_texts)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)

        results.append({
            "Experiment": name,
            "Analyzer": analyzer,
            "Ngram_Range": str(ngram_range),
            "Class_Weight": str(class_weight),
            "Test_Accuracy": round(float(acc), 4),
            "Test_Macro_F1": round(float(macro_f1), 4),
        })

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_preds = preds
            best_name = name

    if save_predictions_path and best_preds is not None:
        err_df = pd.DataFrame({
            "text": list(X_test_texts),
            "true_label": list(y_test),
            "pred_label": list(best_preds),
        })
        err_df["is_error"] = err_df["true_label"] != err_df["pred_label"]
        os.makedirs(os.path.dirname(save_predictions_path) or ".", exist_ok=True)
        err_df.to_csv(save_predictions_path, index=False, encoding="utf-8-sig")
        logger.info(f"Đã lưu predictions ({best_name}) tại: {save_predictions_path}")

    return pd.DataFrame(results).sort_values("Test_Macro_F1", ascending=False).reset_index(drop=True)


# ==================================================================================
# DEMO CHÍNH
# ==================================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  DEMO: Feature Extraction & Model Training (Tiếng Việt)")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Tạo dữ liệu mẫu tối giản để demo (nếu không có file CSV)
    # ----------------------------------------------------------------
    SAMPLE_CSV = DATA_DIR / "sample_data.csv"

    if SAMPLE_CSV.exists():
        print(f"\nĐọc dữ liệu từ {SAMPLE_CSV}...")
        df_demo = pd.read_csv(SAMPLE_CSV, encoding="utf-8")
        # Đảm bảo tên cột đúng
        if "text" not in df_demo.columns or "sentiment" not in df_demo.columns:
            raise ValueError("File CSV phải có cột 'text' và 'sentiment'.")
    else:
        print("\nKhông tìm thấy sample_data.csv – dùng dữ liệu mẫu nội bộ...")
        # Dữ liệu mẫu tối thiểu để chạy demo
        raw_data = [
            # positive
            ("Sản phẩm rất tốt, giao hàng nhanh, tôi rất hài lòng!", "positive"),
            ("Dịch vụ tuyệt vời, nhân viên thân thiện và chuyên nghiệp!", "positive"),
            ("Mua lần đầu mà đã thích ngay, chắc chắn sẽ mua lại.", "positive"),
            ("Hàng đúng mô tả, đẹp, chất lượng tốt.", "positive"),
            ("Cảm ơn shop! Sẽ ủng hộ dài dài 😍", "positive"),
            ("Xuất sắc! Tuyệt vời! Recommend cho mọi người.", "positive"),
            ("Hài lòng 100% với chất lượng sản phẩm này!", "positive"),
            ("Shop ship nhanh, đóng gói cẩn thận, hàng xịn.", "positive"),
            ("Tuyệt vời ông mặt trời !! Mua ngay và luôn !", "positive"),
            ("Good quality, fast delivery! Love it ❤️", "positive"),
            # negative
            ("Hàng kém chất lượng, dùng được 2 ngày là hỏng.", "negative"),
            ("Giao hàng chậm, nhân viên thái độ tệ, thất vọng.", "negative"),
            ("Hàng không đúng mô tả, màu sắc sai hoàn toàn.", "negative"),
            ("Chất lượng tệ hại, mua xong là hối hận ngay.", "negative"),
            ("Lừa đảo! Hàng giả! Báo cáo shop ngay.", "negative"),
            ("Tệ nhất từ trước đến nay, không bao giờ mua lại.", "negative"),
            ("Vô dụng, không xứng với giá tiền bỏ ra.", "negative"),
            ("Nhân viên vô lịch sự, cáu gắt với khách hàng.", "negative"),
            ("Sản phẩm hỏng ngay từ hộp, không dùng được.", "negative"),
            ("Chán lắm rồi, tiền mất tật mang!", "negative"),
            # neutral
            ("Sản phẩm bình thường, không có gì đặc biệt.", "neutral"),
            ("Hàng ok, giá hơi cao so với thị trường.", "neutral"),
            ("Tạm được, dùng thử rồi tính.", "neutral"),
            ("Chưa dùng thử nên chưa đánh giá được.", "neutral"),
            ("Trung bình, không tốt không xấu.", "neutral"),
            ("Vẫn còn chờ hàng, chưa nhận được.", "neutral"),
            ("Nhận hàng rồi, đang dùng thử.", "neutral"),
            ("Không biết nên mua loại này hay loại khác.", "neutral"),
            ("Hàng đã về, để dùng thử vài ngày rồi đánh giá tiếp.", "neutral"),
            ("Giá tiền chấp nhận được, chất lượng trung bình.", "neutral"),
        ]
        df_demo = pd.DataFrame(raw_data, columns=["text", "sentiment"])
        print(f"  Tạo {len(df_demo)} mẫu demo nội bộ.")

    print(f"\nThông tin dataset:")
    print(f"  Tổng số mẫu: {len(df_demo)}")
    print(f"  Phân phối nhãn:\n{df_demo['sentiment'].value_counts().to_string()}")

    # ----------------------------------------------------------------
    # 2. Demo FeatureExtractor độc lập
    # ----------------------------------------------------------------
    print("\n" + "-" * 50)
    print("DEMO FeatureExtractor")
    print("-" * 50)
    fe_demo = FeatureExtractor(
        use_bow=True,
        use_tfidf=True,
        use_ngram=True,
        use_lexicon=True,
        use_toxic=True,
        use_stats=True,
        bow_max_features=500,
        tfidf_max_features=500,
    )
    X_demo = fe_demo.fit_transform(df_demo["text"].tolist())
    print(f"  Kích thước ma trận: {X_demo.shape}")

    # Demo transform trên 3 văn bản mới
    new_texts = [
        "Hàng tốt lắm, giao nhanh, rất thích!",
        "Tệ quá, hàng kém chất lượng, thất vọng!",
        "Bình thường thôi, không có gì đặc biệt.",
    ]
    X_new = fe_demo.transform(new_texts)
    print(f"  Transform 3 mẫu mới: {X_new.shape}")

    # ----------------------------------------------------------------
    # 3. Demo SentimentClassifier từng model
    # ----------------------------------------------------------------
    print("\n" + "-" * 50)
    print("DEMO SentimentClassifier (mỗi model)")
    print("-" * 50)

    texts_all = df_demo["text"].fillna("").tolist()
    labels_all = df_demo["sentiment"].tolist()

    # Tách train/test
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        texts_all, labels_all, test_size=0.2, random_state=42, stratify=labels_all
    )
    fe_main = FeatureExtractor(bow_max_features=500, tfidf_max_features=500)
    X_tr_feat = fe_main.fit_transform(X_tr_raw)
    X_te_feat = fe_main.transform(X_te_raw)

    model_metrics = {}
    for mtype in SUPPORTED_MODELS:
        clf = SentimentClassifier(model_type=mtype)
        clf.train(X_tr_feat, y_tr)
        m = clf.evaluate(X_te_feat, y_te, verbose=True)
        model_metrics[mtype] = m
        # Lưu model
        saved_path = clf.save()

    # Lưu FeatureExtractor
    fe_save_path = MODELS_DIR / "feature_extractor.pkl"
    if JOBLIB_AVAILABLE:
        joblib.dump(fe_main, fe_save_path)
    else:
        with open(fe_save_path, "wb") as f:
            pickle.dump(fe_main, f)
    logger.info(f"Đã lưu FeatureExtractor vào {fe_save_path}")

    # ----------------------------------------------------------------
    # 4. So sánh model bằng cross-validation
    # ----------------------------------------------------------------
    print("\n" + "-" * 50)
    print(f"DEMO compare_models (5-fold CV)")
    print("-" * 50)
    X_full = fe_main.fit_transform(texts_all)
    cmp_df = compare_models(X_full, labels_all, cv=min(5, len(set(labels_all))), verbose=True)
    print("\nBảng so sánh cuối cùng:")
    print(cmp_df.to_string(index=False))

    # ----------------------------------------------------------------
    # 5. Demo dự đoán với model đã lưu
    # ----------------------------------------------------------------
    print("\n" + "-" * 50)
    print("DEMO dự đoán từ model đã lưu (Logistic Regression)")
    print("-" * 50)
    lr_path = MODELS_DIR / "logistic_regression_model.pkl"
    if lr_path.exists():
        # Tải feature extractor
        if JOBLIB_AVAILABLE:
            fe_loaded = joblib.load(fe_save_path)
        else:
            with open(fe_save_path, "rb") as f:
                fe_loaded = pickle.load(f)

        clf_loaded = SentimentClassifier.load(lr_path)
        demo_sentences = [
            "Sản phẩm rất tốt, tôi rất hài lòng! 😊",
            "Chất lượng tệ hại, không bao giờ mua lại.",
            "Hàng bình thường, không có gì đáng nói.",
            "Giao nhanh, đóng gói cẩn thận, cảm ơn shop!",
            "Hỏng ngay sau 1 ngày, lừa đảo!",
        ]
        X_demo_new = fe_loaded.transform(demo_sentences)
        preds = clf_loaded.predict(X_demo_new)
        probas = clf_loaded.predict_proba(X_demo_new)

        print(f"\n{'Văn bản':<55} {'Dự đoán':<12} {'Confidence'}")
        print("-" * 85)
        for sent, pred, proba in zip(demo_sentences, preds, (probas if probas is not None else [None]*len(demo_sentences))):
            conf = f"{max(proba):.2%}" if proba is not None else "N/A"
            print(f"{sent[:53]:<55} {pred:<12} {conf}")

    print("\n" + "=" * 60)
    print("  DEMO HOÀN TẤT – Xem thư mục models/ để tải model!")
    print("=" * 60)
