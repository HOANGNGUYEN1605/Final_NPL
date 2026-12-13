"""
toxic_detector.py
=================
Module phát hiện bình luận độc hại (Toxic Comment Detection) cho tiếng Việt.

Hỗ trợ 2 phương pháp:
  1. Rule-based  : dùng keyword list, regex patterns, heuristics
  2. ML-based    : dùng trained binary classifier (joblib .pkl)

Ngoài ra cung cấp:
  - explain_detection(text) : giải thích lý do bị đánh dấu toxic
  - score_toxicity(text)    : trả về điểm toxic [0.0 – 1.0]

Tác giả : Nhóm đồ án NLP
Ngôn ngữ: Python 3.8+
"""

import re
import os
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Thư viện bên ngoài — import có kiểm tra để không crash khi chưa cài
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False


# ===========================================================================
# Hằng số & danh sách từ khóa mặc định
# ===========================================================================

# Đường dẫn đến file từ khóa toxic (nếu tồn tại)
_DEFAULT_KEYWORD_FILE = Path(__file__).parent / "data" / "toxic_keywords.txt"

# Danh sách từ toxic mặc định (nhẹ, dùng ký tự thay thế) — dự phòng khi
# không tìm thấy file toxic_keywords.txt
_DEFAULT_TOXIC_KEYWORDS: List[str] = [
    "ngu", "khùng", "điên", "vô học", "thô lỗ",
    "mất dạy", "vô dụng", "đồ ngu", "ngu ngốc",
    "chửi", "chó", "lợn", "súc vật", "đần độn",
    "phá hoại", "xấu xa", "tệ hại", "rác rưởi",
    "ghét", "căm thù", "giết", "chết đi",
    "đần", "óc chó", "não cá vàng",
    "cút", "im mồm", "xéo đi", "biến đi",
    "thối", "hôi", "bẩn thỉu",
    "lừa đảo", "giả dối", "lừa lọc", "bịp bợm",
    "hack", "spam", "scam",
]

# Các biểu thức chính quy (regex) phát hiện nội dung xúc phạm
_TOXIC_PATTERNS: List[Tuple[str, str]] = [
    # Viết hoa liên tục cả câu (thường thể hiện la hét, giận dữ)
    (r"\b[A-ZĐÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂẮẶẶỞƯỨ]{4,}\b", "viết_hoa_la_hét"),
    # Lặp lại dấu chấm than nhiều lần (!!!!)
    (r"!{3,}", "dấu_chấm_than_nhiều"),
    # Lặp lại dấu hỏi nhiều lần (????)
    (r"\?{3,}", "dấu_hỏi_nhiều"),
    # Chuỗi ký tự đặc biệt lạ (****  ####)
    (r"[*#@$]{3,}", "ký_tự_đặc_biệt_lặp"),
    # URL rút gọn hoặc bit.ly (spam phổ biến)
    (r"bit\.ly|tinyurl|goo\.gl|t\.co", "link_rút_gọn"),
    # Số điện thoại (spam quảng cáo)
    (r"0[3|5|7|8|9]\d{8}", "số_điện_thoại"),
    # Emoji phổ biến thể hiện tức giận / xúc phạm
    (r"[😡🤬👊💀☠️🖕]", "emoji_tức_giận"),
    # Từ tục bị che ký tự bằng dấu sao (VD: ch*, l**, đ**, c**)
    (r"(?i)\b(?:ch|đ|đm|l|c|m|cl|vl|d)[*]{1,4}\b", "từ_che_ký_tự"),
]

# Từ điển chuẩn hóa teencode đơn giản
_TEENCODE_MAP: Dict[str, str] = {
    "ko": "không", "k": "không", "kh": "không",
    "mk": "mình", "mik": "mình",
    "bk": "bạn", "bn": "bạn",
    "vl": "vãi", "vcl": "vãi",
    "dm": "đm",
    "đm": "đm",
    "clgt": "chả liên quan gì tới",
}

# Ngưỡng điểm toxic để phân loại
_THRESHOLD_RULE   = 0.5   # Rule-based
_THRESHOLD_ML     = 0.5   # ML-based


# ===========================================================================
# Class ToxicDetector
# ===========================================================================

class ToxicDetector:
    """
    Phát hiện bình luận độc hại tiếng Việt bằng hai phương pháp:
      - Rule-based  : keyword matching + regex + heuristics
      - ML-based    : mô hình học máy (nếu được truyền vào)

    Ví dụ sử dụng:
    --------------
    >>> detector = ToxicDetector()
    >>> print(detector.score_toxicity("Sản phẩm rất tốt!"))
    0.0
    >>> print(detector.score_toxicity("Mày ngu thật sự!!!"))
    0.85
    """

    def __init__(
        self,
        keyword_file: Optional[str] = None,
        min_text_length: int = 3,
    ):
        """
        Khởi tạo ToxicDetector.

        Tham số:
        --------
        keyword_file     : Đường dẫn đến file chứa danh sách từ toxic
                           (mỗi dòng một từ/cụm từ). Nếu None thì dùng danh
                           sách mặc định.
        min_text_length  : Độ dài tối thiểu của văn bản (bỏ qua nếu ngắn hơn).
        """
        self.min_text_length = min_text_length
        self.toxic_keywords  = self._load_keywords(keyword_file)
        self.patterns        = _TOXIC_PATTERNS

    # -----------------------------------------------------------------------
    # Phương thức nội bộ
    # -----------------------------------------------------------------------

    def _load_keywords(self, keyword_file: Optional[str]) -> List[str]:
        """Tải và gộp danh sách từ toxic từ file với danh sách mặc định."""
        file_kws: List[str] = []
        if keyword_file and Path(keyword_file).exists():
            file_kws = self._read_keyword_file(keyword_file)
        elif _DEFAULT_KEYWORD_FILE.exists():
            file_kws = self._read_keyword_file(str(_DEFAULT_KEYWORD_FILE))
        # Gộp cả hai danh sách và loại bỏ trùng lặp (giữ nguyên thứ tự)
        merged = list(dict.fromkeys([kw.lower() for kw in (file_kws + _DEFAULT_TOXIC_KEYWORDS)]))
        return merged

    @staticmethod
    def _read_keyword_file(path: str) -> List[str]:
        """Đọc file từ khóa; bỏ qua dòng trống và comment (#)."""
        keywords = []
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()
                    if word and not word.startswith("#"):
                        keywords.append(word.lower())
        except Exception as e:
            print(f"[ToxicDetector] Không đọc được file từ khóa: {e}")
        return keywords

    @staticmethod
    def _normalize(text: str) -> str:
        """Chuẩn hóa văn bản: NFC, lowercase, bỏ ký tự thừa."""
        text = unicodedata.normalize("NFC", text)
        text = text.lower().strip()
        # Thay nhiều khoảng trắng bằng một khoảng trắng
        text = re.sub(r"\s+", " ", text)
        return text

    def _expand_teencode(self, text: str) -> str:
        """Mở rộng teencode thành từ chuẩn."""
        words = text.split()
        return " ".join(_TEENCODE_MAP.get(w, w) for w in words)

    def _extract_matched_keywords(self, text: str) -> List[str]:
        """Trả về danh sách từ toxic tìm thấy trong text."""
        norm = self._normalize(text)
        norm = self._expand_teencode(norm)
        found = []
        for kw in self.toxic_keywords:
            # Dùng word boundary (hoặc cụm từ) để khớp chính xác
            pattern = r"(?<!\w)" + re.escape(kw) + r"(?!\w)"
            if re.search(pattern, norm):
                found.append(kw)
        return found

    def _extract_matched_patterns(self, text: str) -> List[Tuple[str, str]]:
        """Trả về danh sách (pattern_name, matched_text) tìm thấy trong text."""
        matched = []
        for pattern, name in self.patterns:
            hits = re.findall(pattern, text)
            for hit in hits:
                matched.append((name, hit))
        return matched

    # -----------------------------------------------------------------------
    # API công khai
    # -----------------------------------------------------------------------

    def rule_based_detect(self, text: str) -> Dict:
        """
        Phát hiện toxic bằng quy tắc (keyword list + regex + heuristics).

        Tham số:
        --------
        text : Văn bản cần kiểm tra.

        Trả về:
        -------
        dict gồm:
          - is_toxic      (bool)  : True nếu bị đánh dấu toxic
          - score         (float) : Điểm toxic [0.0 – 1.0]
          - matched_kw    (list)  : Từ toxic tìm được
          - matched_pat   (list)  : Pattern toxic tìm được
          - reason        (str)   : Lý do ngắn gọn
        """
        if len(text.strip()) < self.min_text_length:
            return {
                "is_toxic": False, "score": 0.0, "toxicity_score": 0.0,
                "matched_kw": [], "matched_keywords": [], "matched_pat": [],
                "reason": "Văn bản quá ngắn"
            }

        matched_kw  = self._extract_matched_keywords(text)
        matched_pat = self._extract_matched_patterns(text)

        # --- Tính điểm ---
        # Mỗi từ toxic: +0.25 (tối đa 0.75 từ keyword)
        kw_score = min(len(matched_kw) * 0.25, 0.75)
        # Mỗi pattern: +0.10 (tối đa 0.40 từ pattern)
        pat_score = min(len(matched_pat) * 0.10, 0.40)
        # Cộng và chuẩn hóa về [0, 1]
        score = min(kw_score + pat_score, 1.0)

        is_toxic = score >= _THRESHOLD_RULE
        reason_parts = []
        if matched_kw:
            reason_parts.append(f"Chứa từ nhạy cảm: [{', '.join(matched_kw[:5])}]")
        if matched_pat:
            pnames = list({p[0] for p in matched_pat})
            reason_parts.append(f"Vi phạm pattern: [{', '.join(pnames[:3])}]")
        reason = "; ".join(reason_parts) if reason_parts else "Không phát hiện vi phạm"

        return {
            "is_toxic"        : is_toxic,
            "score"           : round(score, 3),
            "toxicity_score"  : round(score, 3),
            "matched_kw"      : matched_kw,
            "matched_keywords": matched_kw,
            "matched_pat"     : matched_pat,
            "reason"          : reason,
        }

    def ml_based_detect(self, text: str, model=None) -> Dict:
        """
        Phát hiện toxic bằng mô hình học máy.

        Tham số:
        --------
        text  : Văn bản cần kiểm tra.
        model : Pipeline sklearn đã được train (gồm vectorizer + classifier).
                Nếu None, trả về kết quả fallback từ rule-based.

        Trả về:
        -------
        dict gồm:
          - is_toxic (bool)
          - score    (float) : xác suất toxic [0.0 – 1.0]
          - method   (str)   : "ml" hoặc "rule_fallback"
        """
        if model is None:
            # Fallback: dùng rule-based
            rb = self.rule_based_detect(text)
            return {
                "is_toxic": rb["is_toxic"],
                "score"   : rb["score"],
                "method"  : "rule_fallback",
            }

        # Dùng model sklearn (phải có predict_proba hoặc decision_function)
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([text])[0]
                # Lấy xác suất class=1 (toxic)
                score = float(proba[1]) if len(proba) > 1 else float(proba[0])
            elif hasattr(model, "decision_function"):
                # LinearSVC không có predict_proba — dùng sigmoid đơn giản
                raw = model.decision_function([text])[0]
                score = 1 / (1 + 2.718 ** (-raw))
            else:
                pred = model.predict([text])[0]
                score = 1.0 if pred == 1 else 0.0

            is_toxic = score >= _THRESHOLD_ML
            return {
                "is_toxic": is_toxic,
                "score"   : round(score, 3),
                "method"  : "ml",
            }
        except Exception as e:
            print(f"[ToxicDetector] Lỗi ML model: {e} — Chuyển sang rule-based")
            rb = self.rule_based_detect(text)
            return {
                "is_toxic": rb["is_toxic"],
                "score"   : rb["score"],
                "method"  : "rule_fallback_error",
            }

    def explain_detection(self, text: str) -> str:
        """
        Giải thích lý do văn bản bị đánh dấu (hoặc không) là toxic.
        Highlight các từ/đoạn vi phạm bằng dấu [[ ]].

        Tham số:
        --------
        text : Văn bản cần giải thích.

        Trả về:
        -------
        Chuỗi giải thích có highlight (str).
        """
        result = self.rule_based_detect(text)
        highlighted = text

        # Highlight từ toxic tìm được
        for kw in result["matched_kw"]:
            pattern = r"(?i)(?<!\w)" + re.escape(kw) + r"(?!\w)"
            highlighted = re.sub(pattern, f"[[{kw.upper()}]]", highlighted)

        lines = [
            "=" * 60,
            f"VĂN BẢN GỐC : {text}",
            f"HIGHLIGHT   : {highlighted}",
            f"KẾT QUẢ     : {'⚠️  TOXIC' if result['is_toxic'] else '✅ AN TOÀN'}",
            f"ĐIỂM TOXIC  : {result['score']:.2f} / 1.00",
            f"LÝ DO       : {result['reason']}",
        ]

        if result["matched_kw"]:
            lines.append(f"TỪ VI PHẠM  : {', '.join(result['matched_kw'])}")
        if result["matched_pat"]:
            pats = [f"{n} ('{m}')" for n, m in result["matched_pat"][:5]]
            lines.append(f"PATTERN     : {'; '.join(pats)}")

        lines.append("=" * 60)
        return "\n".join(lines)

    def score_toxicity(self, text: str, model=None) -> float:
        """
        Trả về điểm toxic của văn bản trong khoảng [0.0 – 1.0].

          0.0 – 0.3  : An toàn
          0.3 – 0.6  : Có thể nhạy cảm
          0.6 – 1.0  : Độc hại (cần xem xét)

        Nếu truyền model sklearn vào, kết hợp cả rule-based và ML.

        Tham số:
        --------
        text  : Văn bản cần đánh giá.
        model : (Tuỳ chọn) pipeline sklearn đã huấn luyện.

        Trả về:
        -------
        float : điểm toxic [0.0 – 1.0]
        """
        rb_result = self.rule_based_detect(text)

        if model is not None:
            ml_result = self.ml_based_detect(text, model)
            if ml_result["method"] == "ml":
                # Trung bình có trọng số: ML 60%, Rule 40%
                combined = 0.6 * ml_result["score"] + 0.4 * rb_result["score"]
                return round(min(combined, 1.0), 3)

        return rb_result["score"]

    def batch_score(self, texts: List[str], model=None) -> List[float]:
        """
        Chấm điểm toxic cho nhiều văn bản cùng lúc.

        Tham số:
        --------
        texts : Danh sách văn bản.
        model : (Tuỳ chọn) pipeline sklearn.

        Trả về:
        -------
        List[float] : danh sách điểm toxic tương ứng.
        """
        return [self.score_toxicity(t, model) for t in texts]


# ===========================================================================
# Hàm tiện ích độc lập
# ===========================================================================

def load_model(model_path: str):
    """
    Tải mô hình sklearn từ file .pkl.

    Tham số:
    --------
    model_path : Đường dẫn đến file model .pkl

    Trả về:
    -------
    model sklearn hoặc None nếu lỗi.
    """
    if not HAS_JOBLIB:
        print("[load_model] joblib chưa được cài. Chạy: pip install joblib")
        return None
    if not Path(model_path).exists():
        print(f"[load_model] Không tìm thấy file: {model_path}")
        return None
    try:
        model = joblib.load(model_path)
        print(f"[load_model] Đã tải model từ: {model_path}")
        return model
    except Exception as e:
        print(f"[load_model] Lỗi khi tải model: {e}")
        return None


def label_toxicity(score: float) -> str:
    """Chuyển điểm số thành nhãn dễ đọc."""
    if score < 0.3:
        return "✅ AN TOÀN"
    elif score < 0.6:
        return "⚠️  CÓ THỂ NHẠY CẢM"
    else:
        return "🚫 ĐỘC HẠI"


# ===========================================================================
# Demo khi chạy trực tiếp
# ===========================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   DEMO: PHÁT HIỆN BÌNH LUẬN ĐỘC HẠI TIẾNG VIỆT")
    print("=" * 60)

    # Khởi tạo detector
    detector = ToxicDetector()

    # Các bình luận mẫu để demo
    sample_comments = [
        # --- Tích cực / An toàn ---
        "Sản phẩm này chất lượng thật sự, mình rất hài lòng! Sẽ ủng hộ tiếp.",
        "Cảm ơn shop đã ship nhanh, đóng gói cẩn thận. 5 sao xứng đáng 🌟",
        "Phim hay lắm, diễn viên演技 tốt, cốt truyện hấp dẫn từ đầu đến cuối.",
        "Chất lượng tốt, giá hợp lý, mình đã mua lần 3 rồi vẫn oke.",

        # --- Trung lập ---
        "Sản phẩm tạm được, không có gì đặc biệt lắm, giá hơi cao.",
        "Giao hàng chậm 2 ngày so với dự kiến nhưng hàng vẫn nguyên vẹn.",

        # --- Tiêu cực nhưng không toxic ---
        "Hàng kém chất lượng, không như mô tả. Thất vọng với shop này.",
        "Dịch vụ khách hàng rất tệ, hỏi mãi không ai trả lời.",

        # --- Toxic nhẹ ---
        "Shop này lừa đảo!!! Hàng giả mà dám bán giá thật á???",
        "Ngu thật, ai lại làm vậy chứ. Mất dạy vl!!!",
        "Cút đi, không ai cần mày ở đây đâu. Im mồm lại đi!!!",
        "Đồ vô học, não cá vàng, không biết gì mà còn cãi!",
    ]

    print(f"\nPhân tích {len(sample_comments)} bình luận mẫu:\n")

    # Bảng kết quả tóm tắt
    header = f"{'#':<3} {'ĐIỂM':>6}  {'NHÃN':<25}  {'BÌNH LUẬN'}"
    print(header)
    print("-" * 80)

    for i, comment in enumerate(sample_comments, 1):
        score = detector.score_toxicity(comment)
        label = label_toxicity(score)
        # Rút gọn bình luận nếu quá dài
        short = comment if len(comment) <= 55 else comment[:52] + "..."
        print(f"{i:<3} {score:>6.2f}  {label:<25}  {short}")

    # Giải thích chi tiết cho 2 trường hợp toxic
    print("\n" + "=" * 60)
    print("GIẢI THÍCH CHI TIẾT — 2 BÌNH LUẬN CÓ NGHI VẤN TOXIC:")
    print("=" * 60)
    for comment in sample_comments[-3:-1]:
        print(detector.explain_detection(comment))
        print()

    # Thử nghiệm batch_score
    print("=" * 60)
    print("BATCH SCORE (5 bình luận đầu):")
    scores = detector.batch_score(sample_comments[:5])
    for text, sc in zip(sample_comments[:5], scores):
        short = text[:50] + "..." if len(text) > 50 else text
        print(f"  [{sc:.2f}] {short}")

    print("\n✅ Demo hoàn tất!\n")
