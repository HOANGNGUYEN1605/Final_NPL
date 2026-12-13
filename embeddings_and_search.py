# -*- coding: utf-8 -*-
"""
embeddings_and_search.py
========================
Module tích hợp công nghệ từ Lab 05 (Word2Vec) và Lab 10 (TF-IDF Search & Similarity):
  1. Word2VecEmbedder (Lab 05):
     - Huấn luyện Word2Vec (CBOW / Skip-gram) trên tập tokens tiếng Việt
     - Tính Average Document Vector & kiểm tra OOV Coverage
     - Tìm từ đồng ngữ cảnh (most_similar)
  2. CommentRetrievalEngine (Lab 10):
     - Lập chỉ mục TF-IDF (sublinear_tf=True, norm="l2")
     - Tìm kiếm bình luận tương đồng theo Cosine Similarity
     - Gợi ý bình luận liên quan (recommend) & tính Precision@k
"""

from typing import List, Dict, Any, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from gensim.models import Word2Vec
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False


# ==============================================================================
# PHẦN 1: WORD2VEC EMBEDDINGS (LAB 05)
# ==============================================================================

class Word2VecEmbedder:
    """
    Huấn luyện và trích xuất vector biểu diễn văn bản bằng Word2Vec (Lab 05).
    """

    # [HÀM] Khởi tạo các siêu tham số Word2Vec (kích thước vector, cửa sổ ngữ cảnh, Skip-gram/CBOW)
    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 1,
        sg: int = 1,
        epochs: int = 20,
        seed: int = 42,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg  # 1 = Skip-gram, 0 = CBOW
        self.epochs = epochs
        self.seed = seed
        self.model = None

    # [HÀM] Huấn luyện mô hình Word2Vec từ danh sách các câu đã tách từ
    def fit(self, token_lists: List[List[str]]) -> "Word2VecEmbedder":
        """Huấn luyện Word2Vec trên danh sách câu đã tách từ."""
        if not GENSIM_AVAILABLE:
            raise ImportError(
                "Thư viện 'gensim' chưa được cài đặt. Cài bằng: pip install gensim"
            )
        sentences = [toks for toks in token_lists if toks]
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            epochs=self.epochs,
            seed=self.seed,
            workers=1,
        )
        return self

    # [HÀM] Lấy trung bình cộng vector các từ trong câu để tạo vector đại diện cho cả bình luận
    def average_document_vector(self, tokens: List[str]) -> np.ndarray:
        """Tính vector trung bình của các token có trong từ điển Word2Vec."""
        if self.model is None:
            raise RuntimeError("Word2Vec chưa được huấn luyện. Hãy gọi fit() trước.")
        valid_vecs = [
            self.model.wv[tok] for tok in tokens if tok in self.model.wv
        ]
        if not valid_vecs:
            return np.zeros(self.vector_size, dtype=np.float32)
        return np.mean(valid_vecs, axis=0)

    # [HÀM] Biến đổi toàn bộ tập văn bản thành ma trận vector (N x vector_size)
    def transform(self, token_lists: List[List[str]]) -> np.ndarray:
        """Biến đổi toàn bộ corpus thành ma trận Document Vectors (N x vector_size)."""
        return np.vstack([self.average_document_vector(toks) for toks in token_lists])

    # [HÀM] Đo tỷ lệ từ nằm trong từ điển (in_vocab) và liệt kê các từ lạ ngoài từ điển (OOV)
    def document_coverage(self, tokens: List[str]) -> Dict[str, Any]:
        """Đo tỷ lệ từ có trong vocabulary vs OOV (Lab 05)."""
        if self.model is None:
            raise RuntimeError("Word2Vec chưa được huấn luyện.")
        if not tokens:
            return {"total": 0, "in_vocab": 0, "oov": [], "coverage": 0.0}
        in_vocab = [t for t in tokens if t in self.model.wv]
        oov = [t for t in tokens if t not in self.model.wv]
        return {
            "total": len(tokens),
            "in_vocab": len(in_vocab),
            "oov": oov,
            "coverage": len(in_vocab) / len(tokens),
        }

    # [HÀM] Tìm top-n từ có ngữ cảnh gần nhất với từ đầu vào trong không gian vector
    def most_similar(self, word: str, topn: int = 5) -> List[Tuple[str, float]]:
        """Tìm top-n từ gần nhất trong không gian Word2Vec."""
        if self.model is None:
            raise RuntimeError("Word2Vec chưa được huấn luyện.")
        if word not in self.model.wv:
            return []
        return self.model.wv.most_similar(word, topn=topn)


# ==============================================================================
# PHẦN 2: TF-IDF RETRIEVAL & SIMILARITY ENGINE (LAB 10)
# ==============================================================================

# [HÀM] Tính chỉ số đánh giá Precision@k cho hệ thống tìm kiếm (nhãn >= 1 là liên quan)
def precision_at_k(relevance_labels: Sequence[int], k: int) -> float:
    """Tính Precision@k theo chuẩn Lab 10 (nhãn >= 1 được tính là relevant)."""
    if k <= 0:
        raise ValueError("k phải > 0")
    if len(relevance_labels) < k:
        raise ValueError("Số lượng nhãn đánh giá ít hơn k")
    return sum(int(label >= 1) for label in relevance_labels[:k]) / k


class CommentRetrievalEngine:
    """
    Hệ thống tìm kiếm và gợi ý bình luận tương đồng dựa trên TF-IDF + Cosine Similarity (Lab 10).
    Hỗ trợ tra cứu các bình luận mẫu/độc hại tương tự để đối chiếu và phân tích lỗi.
    """

    # [HÀM] Khởi tạo các siêu tham số Word2Vec (kích thước vector, cửa sổ ngữ cảnh, Skip-gram/CBOW)
    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: Optional[int] = 5000,
    ):
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.documents: Optional[pd.DataFrame] = None
        self.index_text: Optional[pd.Series] = None
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_matrix = None

    # [HÀM] Học từ điển TF-IDF một lần trên kho bình luận và lưu ma trận đã chuẩn hóa L2
    def build_index(
        self,
        documents: pd.DataFrame,
        text_fields: Sequence[str] = ("text",),
    ) -> "CommentRetrievalEngine":
        """Lập chỉ mục TF-IDF một lần trên tập bình luận (Lab 10 TODO 1A + 1B)."""
        self.documents = documents.reset_index(drop=True).copy()
        fields = [f for f in text_fields if f in self.documents.columns]
        if not fields:
            raise ValueError(f"Không tìm thấy cột văn bản hợp lệ trong {text_fields}")

        self.index_text = (
            self.documents[fields].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
        )
        if not self.index_text.str.len().gt(0).any():
            raise ValueError("Corpus không có văn bản để lập chỉ mục.")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=True,
            norm="l2",
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.index_text)
        return self

    def _format_ranked(
        self,
        scores: np.ndarray,
        top_k: int = 5,
        sentiment: Optional[str] = None,
        exclude_pos: Optional[int] = None,
    ) -> pd.DataFrame:
        order = np.argsort(scores)[::-1]
        rows = []
        for pos in order:
            if exclude_pos is not None and int(pos) == int(exclude_pos):
                continue
            row_data = self.documents.iloc[pos]
            if sentiment is not None and "sentiment" in self.documents.columns:
                if str(row_data["sentiment"]) != sentiment:
                    continue
            item = {
                "doc_pos": int(pos),
                "score": round(float(scores[pos]), 4),
                "text": row_data.get("text", ""),
            }
            if "sentiment" in self.documents.columns:
                item["sentiment"] = row_data["sentiment"]
            if "toxic" in self.documents.columns:
                item["toxic"] = int(row_data["toxic"])
            rows.append(item)
            if len(rows) >= top_k:
                break
        return pd.DataFrame(rows)

    # [HÀM] Tìm top-k bình luận giống câu truy vấn nhất bằng Cosine Similarity
    def search(
        self,
        query: str,
        top_k: int = 5,
        sentiment: Optional[str] = None,
    ) -> pd.DataFrame:
        """Tìm top-k bình luận giống với câu truy vấn (Lab 10 TODO 2)."""
        if self.vectorizer is None or self.doc_matrix is None:
            raise RuntimeError("Index chưa được xây dựng. Hãy gọi build_index() trước.")
        if not query or not query.strip():
            raise ValueError("Query không được để trống.")
        q_vector = self.vectorizer.transform([query])
        scores = (self.doc_matrix @ q_vector.T).toarray().ravel()
        return self._format_ranked(scores, top_k=top_k, sentiment=sentiment)

    # [HÀM] Gợi ý top-k bình luận tương tự với bình luận tại vị trí doc_pos (bỏ qua chính nó)
    def recommend(
        self,
        doc_pos: int,
        top_k: int = 5,
        same_sentiment: bool = False,
    ) -> pd.DataFrame:
        """Gợi ý top-k bình luận tương tự với bình luận tại vị trí doc_pos (Lab 10 TODO 3)."""
        if self.doc_matrix is None or self.documents is None:
            raise RuntimeError("Index chưa được xây dựng.")
        if doc_pos < 0 or doc_pos >= len(self.documents):
            raise IndexError(f"doc_pos={doc_pos} nằm ngoài phạm vi [0, {len(self.documents)-1}]")
        scores = (self.doc_matrix @ self.doc_matrix[doc_pos].T).toarray().ravel()
        sentiment_filter = (
            str(self.documents.iloc[doc_pos]["sentiment"])
            if same_sentiment and "sentiment" in self.documents.columns
            else None
        )
        return self._format_ranked(
            scores, top_k=top_k, sentiment=sentiment_filter, exclude_pos=doc_pos
        )
