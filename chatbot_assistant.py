# -*- coding: utf-8 -*-
"""
chatbot_assistant.py
====================
Trợ lý hội thoại kiểm duyệt NLP theo kiến trúc Lab 09 (Conversational NLP):
  - Hybrid Intent Detection: Rule/Keyword + TF-IDF(char_wb) + LogisticRegression
  - Hỗ trợ nhập tự nhiên (không bắt buộc gõ 'Kiểm tra:' hay 'Tìm:')
  - Entity / Slot Extraction bằng Regex
  - Finite-State Dialog Manager (idle -> awaiting_analyze / awaiting_search -> idle)
"""

import re
from typing import Dict, Any, Optional, Tuple
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_INTENT_TRAINING_DATA = [
    # greet
    ("xin chào", "greet"),
    ("chào bot", "greet"),
    ("hello", "greet"),
    ("hi bạn", "greet"),
    ("alo bạn ơi", "greet"),
    ("chào buổi sáng", "greet"),
    # help
    ("hướng dẫn sử dụng", "help"),
    ("bạn làm được gì", "help"),
    ("giúp tôi với", "help"),
    ("cách dùng như nào", "help"),
    ("trợ giúp", "help"),
    ("menu", "help"),
    # analyze_sentiment
    ("kiểm tra", "analyze_sentiment"),
    ("kiểm tra câu này", "analyze_sentiment"),
    ("kiểm tra giúp tôi", "analyze_sentiment"),
    ("phân tích cảm xúc", "analyze_sentiment"),
    ("phân tích bình luận này", "analyze_sentiment"),
    ("xem câu này tích cực hay tiêu cực", "analyze_sentiment"),
    ("đánh giá bình luận", "analyze_sentiment"),
    ("check cảm xúc", "analyze_sentiment"),
    ("kiểm tra toxic", "analyze_sentiment"),
    ("bình luận này có độc hại không", "analyze_sentiment"),
    # search_similar
    ("tìm", "search_similar"),
    ("tìm kiếm", "search_similar"),
    ("tìm bình luận", "search_similar"),
    ("tìm bình luận giống câu này", "search_similar"),
    ("tìm câu tương tự", "search_similar"),
    ("tra cứu bình luận", "search_similar"),
    ("tìm các đánh giá tương đồng", "search_similar"),
    # goodbye
    ("tạm biệt", "goodbye"),
    ("bye bot", "goodbye"),
    ("cảm ơn tạm biệt", "goodbye"),
    ("cảm ơn nhiều nhé", "goodbye"),
    ("kết thúc nhé", "goodbye"),
    # out_of_scope
    ("hôm nay thời tiết thế nào", "out_of_scope"),
    ("trời hôm nay có mưa không", "out_of_scope"),
    ("giá vàng hôm nay bao nhiêu", "out_of_scope"),
    ("đặt xe từ VKU đến cầu Rồng", "out_of_scope"),
    ("kể chuyện cười đi", "out_of_scope"),
    ("bạn tên là gì", "out_of_scope"),
]


class NLPAssistantBot:
    """
    Chatbot trợ lý kiểm duyệt & tra cứu bình luận (Lab 09).
    Hiểu được cả câu lệnh tự nhiên lẫn câu bình luận gõ trực tiếp.
    """

    def __init__(
        self,
        preprocessor,
        sentiment_pipeline,
        toxic_detector,
        retrieval_engine,
        confidence_threshold: float = 0.32,
    ):
        self.preprocessor = preprocessor
        self.sentiment_pipeline = sentiment_pipeline
        self.toxic_detector = toxic_detector
        self.retrieval_engine = retrieval_engine
        self.confidence_threshold = confidence_threshold

        self.state: str = "idle"
        self.intent_model = self._train_intent_classifier()

    # [HÀM] Huấn luyện mô hình phân loại Intent (char_wb TF-IDF + LogisticRegression)
    @staticmethod
    def _train_intent_classifier() -> Pipeline:
        texts = [t for t, _ in _INTENT_TRAINING_DATA]
        labels = [lbl for _, lbl in _INTENT_TRAINING_DATA]
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ])
        pipe.fit(texts, labels)
        return pipe

    # [HÀM] Cắt bỏ nội dung sau dấu ':' hoặc trong ngoặc kép trước khi đoán Intent để tránh loãng xác suất
    @staticmethod
    def _extract_intent_prefix(message: str) -> str:
        """Tách phần lệnh trước dấu ':' hoặc ngoặc kép để tránh loãng xác suất intent."""
        cleaned = re.sub(r"[\"“”'][^\"“”']+[\"“”']", "", message)
        if ":" in cleaned:
            cleaned = cleaned.split(":", 1)[0]
        return cleaned.lower().strip() or message.lower().strip()

    # [HÀM] Nhận diện ý định (Intent) theo cơ chế lai: Rule từ khóa đầu câu + mô hình ML
    def predict_intent(self, message: str) -> Tuple[str, float]:
        prefix = self._extract_intent_prefix(message)
        lower_msg = message.lower().strip()

        # Hybrid Rule ưu tiên các động từ chỉ ý định rõ ràng
        if re.match(r"^(tìm kiếm|tìm|tra cứu)\b", lower_msg):
            return "search_similar", 0.95
        if re.match(r"^(kiểm tra|phân tích|check|đánh giá)\b", lower_msg):
            return "analyze_sentiment", 0.95

        probs = self.intent_model.predict_proba([prefix])[0]
        classes = list(self.intent_model.classes_)
        idx = int(probs.argmax())
        return classes[idx], float(probs[idx])

    # [HÀM] Trích xuất phần nội dung bình luận/từ khóa (Slot) bằng Regex
    @staticmethod
    def extract_target_text(message: str) -> Optional[str]:
        """Trích xuất nội dung bình luận / từ khóa sau dấu ':', trong ngoặc kép hoặc sau động từ."""
        quote_match = re.search(r"[\"“”']([^\"“”']{2,})[\"“”']", message)
        if quote_match:
            return quote_match.group(1).strip()

        colon_match = re.search(r":\s*(.+)$", message)
        if colon_match:
            return colon_match.group(1).strip()

        kw_match = re.search(
            r"(?:kiểm tra|phân tích|check|đánh giá|tìm kiếm|tìm|tra cứu)\s+(?:câu|bình luận|từ khóa|giúp tôi|giúp mình)?\s*(.+)$",
            message,
            flags=re.IGNORECASE,
        )
        if kw_match:
            candidate = kw_match.group(1).strip()
            generic_phrases = {
                "câu này", "bình luận này", "giúp tôi", "giúp mình",
                "câu này giúp tôi", "bình luận này giúp tôi", "cảm xúc", "toxic"
            }
            if candidate and candidate.lower() not in generic_phrases:
                return candidate
        return None

    # [HÀM] Gọi pipeline cảm xúc + ToxicDetector để trả lời kết quả kiểm duyệt
    def _run_analysis(self, target_text: str) -> str:
        prep = self.preprocessor.preprocess(target_text)
        probs = self.sentiment_pipeline.predict_proba([prep["final_text"]])[0]
        classes = list(self.sentiment_pipeline.classes_)
        idx = int(probs.argmax())
        label, conf = classes[idx], float(probs[idx])
        tox = self.toxic_detector.rule_based_detect(target_text)
        tox_score = tox.get("score", 0.0)
        kws = tox.get("matched_kw", [])

        sent_vi = {
            "positive": "TÍCH CỰC 😊",
            "negative": "TIÊU CỰC 😠",
            "neutral": "TRUNG LẬP 😐",
        }.get(label, label)
        lines = [
            f"📌 **Phân tích câu:** *\"{target_text}\"*",
            f"- **Cảm xúc:** {sent_vi} (Độ tin cậy: `{conf:.1%}`)",
            f"- **Độc hại (Toxic):** {'⚠️ CÓ VI PHẠM' if tox['is_toxic'] else '✅ AN TOÀN'} (`{tox_score:.2f}/1.00`)",
        ]
        if kws:
            lines.append(f"- **Từ khóa vi phạm:** `{', '.join(kws)}`")
        return "\n".join(lines)

    # [HÀM] Gọi CommentRetrievalEngine tìm top-3 bình luận tương đồng
    def _run_search(self, query: str) -> str:
        if self.retrieval_engine is None:
            return "Hiện chưa có chỉ mục dữ liệu để tìm kiếm."
        hits = self.retrieval_engine.search(query, top_k=3)
        if hits.empty:
            return f"Không tìm thấy bình luận nào giống *\"{query}\"*."
        lines = [f"🔍 **Top 3 bình luận tương đồng với** *\"{query}\"*:"]
        for _, row in hits.iterrows():
            lines.append(f"- `[{row['score']:.2f}]` ({row.get('sentiment', '')}) {row['text']}")
        return "\n".join(lines)

    # [HÀM] Điều phối hội thoại chính: xử lý 'hủy' -> Dialog State -> Intent -> tự phân tích câu tự nhiên
    def reply(self, user_message: str) -> Dict[str, Any]:
        msg = (user_message or "").strip()
        if not msg:
            return {
                "response": "Bạn hãy nhập nội dung cần trao đổi nhé.",
                "intent": "empty",
                "confidence": 1.0,
                "state": self.state,
            }

        # Lệnh hủy / reset ở mọi state
        if msg.lower() in ("hủy", "cancel", "reset", "thôi"):
            self.state = "idle"
            return {
                "response": "Đã đặt lại hội thoại. Bạn gửi câu bình luận hoặc từ khóa tìm kiếm tiếp theo nhé!",
                "intent": "cancel",
                "confidence": 1.0,
                "state": self.state,
            }

        # Ưu tiên Dialog State (Context)
        if self.state == "awaiting_analyze":
            self.state = "idle"
            return {
                "response": self._run_analysis(msg),
                "intent": "slot_fill_analyze",
                "confidence": 1.0,
                "state": self.state,
            }

        if self.state == "awaiting_search":
            self.state = "idle"
            return {
                "response": self._run_search(msg),
                "intent": "slot_fill_search",
                "confidence": 1.0,
                "state": self.state,
            }

        # State == idle -> Dự đoán Intent
        intent, conf = self.predict_intent(msg)

        if intent == "greet" and conf >= 0.45:
            return {
                "response": (
                    "Chào bạn! 👋 Bạn có thể **gửi thẳng một bình luận** để tôi phân tích cảm xúc/toxic, "
                    "hoặc gõ `Tìm <từ khóa>` để tra cứu bình luận tương tự!"
                ),
                "intent": intent,
                "confidence": conf,
                "state": self.state,
            }

        if intent == "help" and conf >= 0.45:
            return {
                "response": (
                    "📖 **Cách trò chuyện với tôi:**\n"
                    "- Gửi thẳng câu bình luận bất kỳ (VD: *\"giao hàng chậm quá\"*) → Tự động phân tích.\n"
                    "- Hoặc gõ `Tìm <từ khóa>` (VD: *\"Tìm giao hàng chậm\"*) → Tìm câu tương đồng.\n"
                    "- Gõ `hủy` bất kỳ lúc nào để đặt lại."
                ),
                "intent": intent,
                "confidence": conf,
                "state": self.state,
            }

        if intent == "goodbye" and conf >= 0.45:
            return {
                "response": "Tạm biệt bạn! Chúc bạn bảo vệ đồ án NLP thật tốt nhé 🎓",
                "intent": intent,
                "confidence": conf,
                "state": self.state,
            }

        if intent == "out_of_scope" and conf >= 0.50:
            return {
                "response": (
                    "🤖 Câu này nằm ngoài phạm vi của **Trợ lý Kiểm duyệt NLP**. "
                    "Bạn hãy gửi bình luận cần đánh giá cảm xúc/toxic hoặc gõ `Tìm <từ khóa>` nhé!"
                ),
                "intent": "out_of_scope",
                "confidence": conf,
                "state": self.state,
            }

        if intent == "analyze_sentiment":
            target = self.extract_target_text(msg)
            if target:
                return {
                    "response": self._run_analysis(target),
                    "intent": intent,
                    "confidence": conf,
                    "state": self.state,
                }
            self.state = "awaiting_analyze"
            return {
                "response": "Bạn muốn kiểm tra bình luận nào? Hãy gửi nội dung câu đó cho tôi nhé:",
                "intent": intent,
                "confidence": conf,
                "state": self.state,
            }

        if intent == "search_similar":
            target = self.extract_target_text(msg)
            if target:
                return {
                    "response": self._run_search(target),
                    "intent": intent,
                    "confidence": conf,
                    "state": self.state,
                }
            self.state = "awaiting_search"
            return {
                "response": "Bạn muốn tìm bình luận tương đồng với từ khóa hoặc câu nào?",
                "intent": intent,
                "confidence": conf,
                "state": self.state,
            }

        # Hành vi tự nhiên: nếu người dùng gõ thẳng 1 câu bình luận (>= 2 từ)
        # mà không phải chào hỏi/ngoài phạm vi -> tự động phân tích luôn!
        if len(msg.split()) >= 2:
            analysis = self._run_analysis(msg)
            return {
                "response": f"{analysis}\n\n*(Mẹo: gõ `Tìm {msg}` nếu bạn muốn tìm các câu tương tự)*",
                "intent": "auto_analyze",
                "confidence": conf,
                "state": self.state,
            }

        return {
            "response": (
                "Bạn hãy nhập một câu bình luận dài hơn (hoặc gõ `hướng dẫn`) "
                "để tôi phân tích cảm xúc & toxic giúp bạn nhé!"
            ),
            "intent": "fallback",
            "confidence": conf,
            "state": self.state,
        }
