# -*- coding: utf-8 -*-
"""
Module tiền xử lý văn bản tiếng Việt cho NLP Sentiment Analysis
================================================================
Tác giả: NLP Sentiment VN Project
Mô tả:
    Module này cung cấp lớp VietnameseTextPreprocessor thực hiện đầy đủ
    các bước tiền xử lý văn bản tiếng Việt, bao gồm:
      1. Làm sạch văn bản (HTML, URL, ký tự đặc biệt)
      2. Chuẩn hóa Unicode (NFC)
      3. Chuyển chữ thường (lowercase)
      4. Chuẩn hóa teencode / viết tắt tiếng Việt
      5. Tách từ (tokenization) — dùng underthesea nếu có, fallback regex
      6. Loại bỏ stopwords từ file stopwords_vi.txt
      7. Stemming/Lemmatization đơn giản cho tiếng Việt
      8. Xây dựng vocabulary
      9. Pipeline hoàn chỉnh trả về dict từng bước trung gian

Yêu cầu:
    - Python 3.8+
    - underthesea (tùy chọn, cài bằng: pip install underthesea)
    - file data/stopwords_vi.txt trong cùng thư mục dự án

Ví dụ sử dụng::
    from preprocessing import VietnameseTextPreprocessor
    prep = VietnameseTextPreprocessor()
    result = prep.preprocess("Sản phẩm này rất tốt, mk mua lần 2 rồi!")
    print(result['tokens'])
"""

import re
import os
import unicodedata
import logging
from typing import Dict, List, Optional, Any
from collections import Counter

# ---------------------------------------------------------------------------
# Thử import underthesea; nếu chưa cài sẽ dùng fallback tự viết bằng regex
# ---------------------------------------------------------------------------
try:
    from underthesea import (
        word_tokenize as uts_tokenize,
        sent_tokenize as uts_sent_tokenize,
        pos_tag as uts_pos_tag,
        ner as uts_ner,
    )
    UNDERTHESEA_AVAILABLE = True
    logging.info("underthesea đã được tải thành công.")
except ImportError:
    UNDERTHESEA_AVAILABLE = False
    logging.warning(
        "underthesea chưa được cài. Sử dụng tokenizer fallback (regex). "
        "Cài bằng: pip install underthesea"
    )

# ---------------------------------------------------------------------------
# Cấu hình logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("preprocessing_vi")

# ---------------------------------------------------------------------------
# Từ điển teencode / viết tắt tiếng Việt phổ biến (~30 mục)
# ---------------------------------------------------------------------------
TEENCODE_DICT: Dict[str, str] = {
    # Viết tắt phổ biến trên mạng xã hội
    "mk": "mình",
    "mik": "mình",
    "m": "mình",
    "b": "bạn",
    "bn": "bạn",
    "bj": "bị",
    "ko": "không",
    "k": "không",
    "kh": "không",
    "khong": "không",
    "cx": "cũng",
    "cg": "cũng",
    "dc": "được",
    "đc": "được",
    "dk": "được",
    "vs": "với",
    "v": "vậy",
    "vt": "vậy thì",
    "nt": "nhắn tin",
    "ntn": "như thế nào",
    "ns": "nói",
    "sp": "sản phẩm",
    "sl": "số lượng",
    "ck": "chồng",
    "vk": "vợ",
    "ad": "admin",
    "pn": "phụ nữ",
    "mn": "mọi người",
    "bthg": "bình thường",
    "tl": "trả lời",
    "rep": "trả lời",
    "ship": "giao hàng",
    "ok": "được",
    "oke": "được",
    "oce": "được",
    "nha": "nhé",
    "nhe": "nhé",
    "iu": "yêu",
    "iuu": "yêu",
    "ng": "người",
    "ngta": "người ta",
    "hqua": "hôm qua",
    "hn": "hôm nay",
    "mai": "ngày mai",
    "trc": "trước",
    "sau": "sau",
    "hd": "hướng dẫn",
}

# ---------------------------------------------------------------------------
# Các pattern regex dùng chung
# ---------------------------------------------------------------------------
# Pattern HTML tags
_RE_HTML = re.compile(r"<[^>]+>", re.IGNORECASE)
# Pattern URL
_RE_URL = re.compile(
    r"https?://[^\s]+"
    r"|www\.[^\s]+"
    r"|[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)
# Pattern emoji unicode (giữ lại dưới dạng placeholder hoặc xóa)
_RE_EMOJI = re.compile(
    "[\U00010000-\U0010ffff"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F9FF"
    "\u2600-\u26FF\u2700-\u27BF]",
    flags=re.UNICODE,
)
# Pattern ký tự đặc biệt (giữ lại chữ cái, số, khoảng trắng, dấu câu cơ bản)
_RE_SPECIAL = re.compile(r"[^\w\s\.,!?;:\-\(\)\"\'%]", re.UNICODE)
# Pattern khoảng trắng thừa
_RE_WHITESPACE = re.compile(r"\s+")
# Pattern số
_RE_NUMBER = re.compile(r"\b\d+([.,]\d+)?\b")


class VietnameseTextPreprocessor:
    """
    Lớp tiền xử lý văn bản tiếng Việt cho bài toán phân tích cảm xúc.

    Attributes:
        stopwords (set): Tập hợp các stopword tiếng Việt.
        teencode_dict (dict): Từ điển teencode / viết tắt.
        vocabulary (Counter): Bộ từ điển được xây dựng từ dữ liệu huấn luyện.
        stopwords_path (str): Đường dẫn file stopwords_vi.txt.
        remove_emoji (bool): Có xóa emoji hay không (mặc định True).
        remove_numbers (bool): Có xóa số hay không (mặc định False).
        min_token_length (int): Độ dài tối thiểu của token (mặc định 1).
    """

    def __init__(
        self,
        stopwords_path: Optional[str] = None,
        teencode_dict: Optional[Dict[str, str]] = None,
        remove_emoji: bool = True,
        remove_numbers: bool = False,
        min_token_length: int = 1,
    ):
        """
        Khởi tạo VietnameseTextPreprocessor.

        Args:
            stopwords_path: Đường dẫn file stopwords_vi.txt.
                            Nếu None, tự động tìm trong thư mục data/.
            teencode_dict: Từ điển teencode tùy chỉnh. Nếu None dùng mặc định.
            remove_emoji: Có xóa emoji khỏi văn bản hay không.
            remove_numbers: Có xóa các số khỏi văn bản hay không.
            min_token_length: Độ dài tối thiểu (số ký tự) của token hợp lệ.
        """
        self.remove_emoji = remove_emoji
        self.remove_numbers = remove_numbers
        self.min_token_length = min_token_length

        # Nạp từ điển teencode
        self.teencode_dict: Dict[str, str] = (
            teencode_dict if teencode_dict is not None else TEENCODE_DICT.copy()
        )

        # Nạp stopwords
        self.stopwords_path = stopwords_path or self._default_stopwords_path()
        self.stopwords: set = self._load_stopwords(self.stopwords_path)

        # Vocabulary được xây dựng qua batch_preprocess
        self.vocabulary: Counter = Counter()

        logger.info(
            "VietnameseTextPreprocessor khởi tạo thành công. "
            f"Stopwords: {len(self.stopwords)}, "
            f"Teencode entries: {len(self.teencode_dict)}, "
            f"underthesea: {'có' if UNDERTHESEA_AVAILABLE else 'không'}"
        )

    # ------------------------------------------------------------------
    # Các phương thức nội bộ (private)
    # ------------------------------------------------------------------

    @staticmethod
    def _default_stopwords_path() -> str:
        """Trả về đường dẫn mặc định file stopwords_vi.txt."""
        # Tìm trong data/ cùng cấp với file này
        base = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(base, "data", "stopwords_vi.txt")

    @staticmethod
    def _load_stopwords(path: str) -> set:
        """
        Đọc danh sách stopwords từ file văn bản.

        Args:
            path: Đường dẫn file (mỗi dòng một stopword).

        Returns:
            Tập hợp (set) các stopword đã chuẩn hóa thành chữ thường.
        """
        if not os.path.isfile(path):
            logger.warning(
                f"Không tìm thấy file stopwords tại: {path}. "
                "Sử dụng danh sách stopwords tích hợp sẵn."
            )
            return _BUILTIN_STOPWORDS.copy()

        with open(path, encoding="utf-8") as f:
            words = {line.strip().lower() for line in f if line.strip()}

        logger.info(f"Đã nạp {len(words)} stopwords từ {path}")
        return words

    # ------------------------------------------------------------------
    # Bước 1: Làm sạch văn bản
    # ------------------------------------------------------------------

    def clean_text(self, text: str) -> str:
        """
        Làm sạch văn bản: xóa HTML, URL, emoji (tùy chọn), ký tự đặc biệt,
        khoảng trắng thừa.

        Args:
            text: Chuỗi văn bản đầu vào.

        Returns:
            Chuỗi văn bản đã làm sạch.
        """
        if not isinstance(text, str):
            text = str(text)

        # Xóa HTML tags
        text = _RE_HTML.sub(" ", text)

        # Xóa URL và email
        text = _RE_URL.sub(" ", text)

        # Xóa emoji nếu được yêu cầu
        if self.remove_emoji:
            text = _RE_EMOJI.sub(" ", text)

        # Xóa ký tự đặc biệt (giữ chữ cái Unicode, số, dấu câu cơ bản)
        text = _RE_SPECIAL.sub(" ", text)

        # Chuẩn hóa khoảng trắng
        text = _RE_WHITESPACE.sub(" ", text).strip()

        return text

    # ------------------------------------------------------------------
    # Bước 2: Chuẩn hóa Unicode
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """
        Chuẩn hóa Unicode theo dạng NFC (Canonical Decomposition, Canonical Composition).
        Đảm bảo các ký tự có dấu tiếng Việt ở dạng tổ hợp chuẩn.

        Args:
            text: Chuỗi văn bản đầu vào.

        Returns:
            Chuỗi đã chuẩn hóa NFC.
        """
        return unicodedata.normalize("NFC", text)

    # ------------------------------------------------------------------
    # Bước 3: Chuyển chữ thường
    # ------------------------------------------------------------------

    @staticmethod
    def to_lowercase(text: str) -> str:
        """
        Chuyển toàn bộ văn bản thành chữ thường.

        Args:
            text: Chuỗi văn bản.

        Returns:
            Chuỗi chữ thường.
        """
        return text.lower()

    # ------------------------------------------------------------------
    # Bước 4: Chuẩn hóa teencode
    # ------------------------------------------------------------------

    def normalize_teencode(self, text: str) -> str:
        """
        Thay thế các từ teencode / viết tắt thành dạng đầy đủ tiếng Việt.
        Chỉ thay thế các từ độc lập (word boundary).

        Args:
            text: Chuỗi văn bản đã lowercase.

        Returns:
            Chuỗi văn bản sau khi chuẩn hóa teencode.
        """
        tokens = text.split()
        normalized = []
        for token in tokens:
            # Tra cứu trong từ điển, giữ nguyên nếu không có
            normalized.append(self.teencode_dict.get(token, token))
        return " ".join(normalized)

    # ------------------------------------------------------------------
    # Bước 5: Tách từ (tokenization)
    # ------------------------------------------------------------------

    def tokenize(self, text: str) -> List[str]:
        """
        Tách từ tiếng Việt.

        Ưu tiên dùng underthesea.word_tokenize nếu đã cài đặt.
        Nếu chưa, sử dụng tokenizer fallback đơn giản dựa trên khoảng trắng
        và regex.

        Args:
            text: Chuỗi văn bản đã chuẩn hóa.

        Returns:
            Danh sách các token (từ).
        """
        if UNDERTHESEA_AVAILABLE:
            try:
                # underthesea trả về list token, dấu gạch dưới nối từ ghép
                tokens = uts_tokenize(text, format="text").split()
                return tokens
            except Exception as e:
                logger.warning(f"underthesea lỗi ({e}), dùng fallback.")

        # Fallback: tách theo khoảng trắng, loại bỏ token trống và dấu câu thuần
        tokens = re.findall(r"[\w_]+", text, re.UNICODE)
        return tokens

    # ------------------------------------------------------------------
    # Bước 6: Loại bỏ stopwords
    # ------------------------------------------------------------------

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Lọc bỏ các stopword khỏi danh sách token.

        Args:
            tokens: Danh sách token đầu vào.

        Returns:
            Danh sách token sau khi loại bỏ stopword.
        """
        filtered = [
            tok for tok in tokens
            if tok.lower() not in self.stopwords
            and len(tok) >= self.min_token_length
        ]
        return filtered

    # ------------------------------------------------------------------
    # Bước 7: Stemming / Lemmatization đơn giản tiếng Việt
    # ------------------------------------------------------------------

    @staticmethod
    def simple_stem(tokens: List[str]) -> List[str]:
        """
        Stemming / Lemmatization đơn giản cho tiếng Việt.

        Tiếng Việt là ngôn ngữ đơn âm tiết, không chia hình thái như tiếng Anh.
        Phương pháp áp dụng:
          - Loại bỏ tiền tố phổ biến: "những", "các", "mọi", "một"
            khi chúng đứng riêng (đã được xử lý ở bước stopwords).
          - Chuẩn hóa một số biến thể viết:
            * Lặp ký tự cuối quá mức (vd: "okkkk" → "ok", "đẹpppp" → "đẹp")
            * Chuyển hình thức nhấn mạnh bằng lặp từ (vd: "rất rất" → "rất")

        Args:
            tokens: Danh sách token.

        Returns:
            Danh sách token sau stemming.
        """
        stemmed = []
        for tok in tokens:
            # Rút gọn ký tự lặp quá 2 lần (vd: "đẹppppp" → "đẹpp")
            # Áp dụng cho ký tự ASCII thông thường để không phá dấu tiếng Việt
            tok = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", tok)
            stemmed.append(tok)

        # Loại bỏ từ lặp liên tiếp (vd: ["rất", "rất"] → ["rất"])
        deduped = []
        for i, tok in enumerate(stemmed):
            if i == 0 or tok != stemmed[i - 1]:
                deduped.append(tok)

        return deduped

    # ------------------------------------------------------------------
    # Bước 8: Xây dựng vocabulary
    # ------------------------------------------------------------------

    def build_vocabulary(self, token_lists: List[List[str]]) -> Counter:
        """
        Xây dựng bộ từ điển (vocabulary) từ danh sách các token.
        Kết quả được lưu vào thuộc tính self.vocabulary.

        Args:
            token_lists: Danh sách các danh sách token (đầu ra từ batch_preprocess).

        Returns:
            Counter ánh xạ từ → tần suất xuất hiện.
        """
        for tokens in token_lists:
            self.vocabulary.update(tokens)
        logger.info(f"Vocabulary đã xây dựng: {len(self.vocabulary)} từ duy nhất.")
        return self.vocabulary

    def get_top_vocab(self, n: int = 100) -> List[tuple]:
        """
        Lấy n từ phổ biến nhất trong vocabulary.

        Args:
            n: Số từ muốn lấy.

        Returns:
            Danh sách tuple (từ, tần suất) sắp xếp giảm dần.
        """
        return self.vocabulary.most_common(n)

    # ------------------------------------------------------------------
    # Bước 9: Pipeline hoàn chỉnh
    # ------------------------------------------------------------------

    def preprocess(self, text: str) -> Dict[str, Any]:
        """
        Pipeline tiền xử lý hoàn chỉnh cho một văn bản.

        Thực hiện tuần tự 7 bước và trả về dict chứa kết quả trung gian
        của từng bước để dễ debug và theo dõi.

        Args:
            text: Chuỗi văn bản đầu vào (tiếng Việt).

        Returns:
            Dict với các key:
                - ``original``: Văn bản gốc.
                - ``cleaned``: Sau bước làm sạch.
                - ``unicode_normalized``: Sau chuẩn hóa Unicode NFC.
                - ``lowercased``: Sau chuyển chữ thường.
                - ``teencode_normalized``: Sau chuẩn hóa teencode.
                - ``tokens``: Danh sách token sau tách từ.
                - ``tokens_no_stopwords``: Token sau loại bỏ stopwords.
                - ``tokens_stemmed``: Token sau stemming.
                - ``final_text``: Văn bản cuối (join các token_stemmed).
                - ``token_count``: Số lượng token cuối.

        Ví dụ::
            prep = VietnameseTextPreprocessor()
            result = prep.preprocess("Sản phẩm quá tốt, mk mua lần 2 rồi!!!")
            # result['tokens_stemmed'] → ['sản_phẩm', 'tốt', 'mình', 'mua']
        """
        # Lưu văn bản gốc
        step_original = text

        # Bước 1: Làm sạch
        step_cleaned = self.clean_text(text)

        # Bước 2: Chuẩn hóa Unicode
        step_unicode = self.normalize_unicode(step_cleaned)

        # Bước 3: Lowercase
        step_lower = self.to_lowercase(step_unicode)

        # Bước 4: Chuẩn hóa teencode
        step_teencode = self.normalize_teencode(step_lower)

        # Bước 5: Tokenization
        step_tokens = self.tokenize(step_teencode)

        # Bước 6: Loại bỏ stopwords
        step_no_stop = self.remove_stopwords(step_tokens)

        # Bước 7: Stemming
        step_stemmed = self.simple_stem(step_no_stop)

        # Ghép lại thành văn bản cuối
        final_text = " ".join(step_stemmed)

        return {
            "original": step_original,
            "cleaned": step_cleaned,
            "unicode_normalized": step_unicode,
            "lowercased": step_lower,
            "teencode_normalized": step_teencode,
            "tokens": step_tokens,
            "tokens_no_stopwords": step_no_stop,
            "tokens_stemmed": step_stemmed,
            "final_text": final_text,
            "cleaned_text": final_text,
            "token_count": len(step_stemmed),
        }

    def batch_preprocess(
        self,
        texts: List[str],
        build_vocab: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Tiền xử lý hàng loạt danh sách văn bản.

        Args:
            texts: Danh sách chuỗi văn bản đầu vào.
            build_vocab: Nếu True, tự động cập nhật self.vocabulary
                         sau khi xử lý tất cả văn bản.

        Returns:
            Danh sách dict kết quả (cùng cấu trúc với preprocess()).
        """
        results = []
        for i, text in enumerate(texts):
            try:
                result = self.preprocess(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Lỗi xử lý văn bản #{i}: {e}")
                # Thêm bản ghi lỗi để không mất dòng
                results.append({
                    "original": text,
                    "error": str(e),
                    "tokens_stemmed": [],
                    "final_text": "",
                    "cleaned_text": "",
                    "token_count": 0,
                })

        # Cập nhật vocabulary
        if build_vocab:
            token_lists = [r.get("tokens_stemmed", []) for r in results]
            self.build_vocabulary(token_lists)

        logger.info(f"batch_preprocess hoàn thành: {len(results)} văn bản.")
        return results

    # ------------------------------------------------------------------
    # Bổ sung theo Lab 01 & Lab 03: Linguistic Analysis & Config-driven
    # ------------------------------------------------------------------

    def analyze_linguistic_features(self, text: str) -> Dict[str, Any]:
        """
        Phân tích ngôn ngữ học cơ bản theo Lab 01 bằng underthesea:
        Sentence Segmentation, Word Segmentation, POS Tagging và NER.
        """
        if not text or not isinstance(text, str):
            return {"sentences": [], "tokens": [], "pos_tags": [], "ner": []}

        norm_text = self.normalize_unicode(text.strip())
        if UNDERTHESEA_AVAILABLE:
            sentences = uts_sent_tokenize(norm_text)
            tokens = uts_tokenize(norm_text, format="text").split()
            pos_tags = uts_pos_tag(norm_text)
            entities = uts_ner(norm_text)
        else:
            sentences = [s.strip() for s in re.split(r"[.!?]+", norm_text) if s.strip()]
            tokens = self.tokenize(norm_text)
            pos_tags = [(t, "X") for t in tokens]
            entities = []

        return {
            "sentences": sentences,
            "tokens": tokens,
            "pos_tags": pos_tags,
            "ner": entities,
        }

    def preprocess_vi(
        self,
        text: str,
        config: Optional[Dict[str, bool]] = None,
    ) -> str:
        """
        Hàm tiền xử lý có cấu hình linh hoạt theo chuẩn Lab 03
        (hỗ trợ so sánh Config A vs Config B).

        Args:
            text: Văn bản đầu vào.
            config: Dict cấu hình các bước bật/tắt:
                - unicode_nfc (bool, mặc định True)
                - lowercase (bool, mặc định True)
                - teencode (bool, mặc định True)
                - segment (bool, mặc định True)
                - remove_punctuation (bool, mặc định True)
                - remove_numbers (bool, mặc định False)
                - remove_stopwords (bool, mặc định True)
        """
        cfg = {
            "unicode_nfc": True,
            "lowercase": True,
            "teencode": True,
            "segment": True,
            "remove_punctuation": True,
            "remove_numbers": False,
            "remove_stopwords": True,
        }
        if config:
            cfg.update(config)

        out = str(text or "")
        if cfg["unicode_nfc"]:
            out = unicodedata.normalize("NFC", out)
        out = re.sub(r"\s+", " ", out).strip()

        if cfg["lowercase"]:
            out = out.lower()
        if cfg["teencode"]:
            out = self.normalize_teencode(out)
        if cfg["remove_punctuation"]:
            out = re.sub(r"[^\w\s_]", " ", out)
        if cfg["remove_numbers"]:
            out = re.sub(r"\d+", " ", out)

        out = re.sub(r"\s+", " ", out).strip()

        if cfg["segment"]:
            tokens = self.tokenize(out)
        else:
            tokens = out.split()

        if cfg["remove_stopwords"]:
            tokens = self.remove_stopwords(tokens)

        return " ".join(tokens)


# ---------------------------------------------------------------------------
# Stopwords tích hợp sẵn (dùng khi không tìm thấy file stopwords_vi.txt)
# ---------------------------------------------------------------------------
_BUILTIN_STOPWORDS: set = {
    "và", "của", "là", "có", "được", "trong", "đó", "này", "cho", "với",
    "từ", "một", "những", "các", "để", "theo", "như", "về", "tại", "khi",
    "bị", "lên", "ra", "đã", "sẽ", "đang", "mà", "hay", "hoặc", "nếu",
    "thì", "vì", "do", "nên", "cũng", "vẫn", "còn", "rất", "quá", "hơn",
    "nhất", "mình", "bạn", "anh", "chị", "em", "họ", "chúng", "tôi", "ta",
    "nhiều", "ít", "mỗi", "mọi", "tất", "cả", "gì", "ai", "đâu", "nào",
    "sao", "bao", "giờ", "lúc", "khi", "trước", "sau", "trên", "dưới",
    "trong", "ngoài", "giữa", "đây", "kia", "đó", "ở", "vào", "ra", "lên",
    "xuống", "qua", "lại", "đi", "về", "thì", "mà", "nhưng", "song",
}


# ===========================================================================
# Demo chính
# ===========================================================================
if __name__ == "__main__":
    import json

    print("=" * 70)
    print("DEMO: VietnameseTextPreprocessor")
    print("=" * 70)

    # Khởi tạo bộ tiền xử lý
    prep = VietnameseTextPreprocessor()

    # 5 ví dụ văn bản tiếng Việt thực tế
    examples = [
        # 1. Bình luận tích cực với teencode và emoji
        "Sp này mk mua lần 2 rồi, chất lượng quá tốt luôn 😍 ship nhanh nữa!",

        # 2. Bình luận tiêu cực với HTML và URL
        "<b>Hàng kém chất lượng</b> ko như quảng cáo!! Xem thêm: https://example.com/review",

        # 3. Bình luận trung tính với viết tắt
        "Mn ơi sp này bthg thôi, k có gì đặc biệt, dc cái giá rẻ",

        # 4. Phản hồi dịch vụ khách hàng
        "ad ơi đơn hàng của mk chưa ship mà đã 3 ngày rồi, tl mk vs",

        # 5. Bình luận tiếng Việt chuẩn, phức tạp
        "Sản phẩm rất rất tốt, đóng gói cẩn thận, giao hàng đúng hẹn, "
        "sẽ ủng hộ shop dài dài. Cảm ơn shop nhiều nhé!",
    ]

    # Chạy từng ví dụ
    for idx, text in enumerate(examples, 1):
        print(f"\n--- Ví dụ {idx} ---")
        result = prep.preprocess(text)
        print(f"  Gốc            : {result['original']}")
        print(f"  Làm sạch       : {result['cleaned']}")
        print(f"  Lowercase      : {result['lowercased']}")
        print(f"  Teencode       : {result['teencode_normalized']}")
        print(f"  Tokens         : {result['tokens']}")
        print(f"  Bỏ stopwords   : {result['tokens_no_stopwords']}")
        print(f"  Stemmed        : {result['tokens_stemmed']}")
        print(f"  Văn bản cuối   : {result['final_text']}")
        print(f"  Số token       : {result['token_count']}")

    # Demo batch_preprocess
    print("\n" + "=" * 70)
    print("DEMO: batch_preprocess + Vocabulary")
    print("=" * 70)
    batch_results = prep.batch_preprocess(examples, build_vocab=True)

    print(f"\nTổng văn bản đã xử lý: {len(batch_results)}")
    print(f"Kích thước vocabulary : {len(prep.vocabulary)}")
    print(f"Top 15 từ phổ biến    : {prep.get_top_vocab(15)}")

    # Xuất JSON cho 1 ví dụ
    print("\n--- Kết quả JSON đầy đủ cho ví dụ 1 ---")
    print(json.dumps(batch_results[0], ensure_ascii=False, indent=2))
