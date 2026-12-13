# -*- coding: utf-8 -*-
"""
web_crawler.py
==============
Module thu thập và làm sạch văn bản từ URL trang web theo chuẩn Lab 02:
  - Tải HTML bằng requests (safe_get)
  - Phân tích DOM bằng BeautifulSoup, loại bỏ script/style/nav
  - Làm sạch văn bản (clean_extracted_text) và tách câu (sent_tokenize)
"""

import re
from typing import Dict, List, Any

try:
    import requests
    from bs4 import BeautifulSoup
    CRAWLER_AVAILABLE = True
except ImportError:
    CRAWLER_AVAILABLE = False

try:
    from underthesea import sent_tokenize as uts_sent_tokenize
    HAS_UTS_SENT = True
except ImportError:
    HAS_UTS_SENT = False


# ==============================================================================
# [HÀM 1] Làm sạch chuỗi văn bản trích xuất từ HTML
# Tác dụng: Gom nhiều dấu cách / tab / xuống dòng thừa thành 1 dấu cách.
# ==============================================================================
def clean_extracted_text(text: str) -> str:
    """Làm sạch văn bản trích xuất từ HTML theo Lab 02."""
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==============================================================================
# [HÀM 2] Tải trang web từ URL, lọc thẻ rác và tách thành từng câu sạch
# Tác dụng: Cấp dữ liệu văn bản từ Internet cho mô hình phân tích cảm xúc/toxic.
# ==============================================================================
def fetch_and_extract_sentences(
    url: str,
    timeout: int = 12,
    min_sentence_len: int = 15,
    max_sentences: int = 40,
) -> Dict[str, Any]:
    """
    Tải nội dung từ URL, trích xuất tiêu đề và các câu văn bản sạch.

    Returns:
        Dict gồm: ok (bool), title (str), sentences (List[str]), error (str)
    """
    if not CRAWLER_AVAILABLE:
        return {
            "ok": False,
            "title": "",
            "sentences": [],
            "error": "Chưa cài 'requests' và 'beautifulsoup4'. Chạy: pip install requests beautifulsoup4",
        }

    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return {
            "ok": False,
            "title": "",
            "sentences": [],
            "error": "URL phải bắt đầu bằng http:// hoặc https://",
        }

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
    except Exception as exc:
        return {
            "ok": False,
            "title": "",
            "sentences": [],
            "error": f"Không thể tải trang web: {exc}",
        }

    soup = BeautifulSoup(resp.text, "html.parser")
    title = clean_extracted_text(soup.title.get_text()) if soup.title else url

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    paragraphs: List[str] = []
    for p in soup.find_all(["p", "li", "h1", "h2", "h3"]):
        txt = clean_extracted_text(p.get_text(" ", strip=True))
        if len(txt) >= min_sentence_len:
            paragraphs.append(txt)

    sentences: List[str] = []
    seen = set()
    for para in paragraphs:
        sents = (
            uts_sent_tokenize(para)
            if HAS_UTS_SENT
            else [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        )
        for s in sents:
            s_clean = clean_extracted_text(s)
            if len(s_clean) >= min_sentence_len and s_clean not in seen:
                seen.add(s_clean)
                sentences.append(s_clean)
                if len(sentences) >= max_sentences:
                    return {
                        "ok": True,
                        "title": title,
                        "sentences": sentences,
                        "error": "",
                    }

    if not sentences:
        return {
            "ok": False,
            "title": title,
            "sentences": [],
            "error": "Không trích xuất được câu văn bản phù hợp từ trang này.",
        }

    return {"ok": True, "title": title, "sentences": sentences, "error": ""}
