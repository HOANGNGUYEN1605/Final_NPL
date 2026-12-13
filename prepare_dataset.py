# -*- coding: utf-8 -*-
"""
prepare_dataset.py
==================
Script tải và hợp nhất bộ dữ liệu tiếng Việt quy mô lớn từ các nguồn học thuật/công khai trên Hugging Face:
  1. Sentiment Analysis:
     - Ưu tiên: uitnlp/vietnamese_students_feedback (UIT-VSFC - Nguyen et al., KSE 2018)
     - Dự phòng công khai: h-i-e-u/vietnamese-SA-dataset, minhtoan/vietnamese-comment-sentiment
  2. Toxic / Hate Speech Detection:
     - Ưu tiên: visolex/ViHSD (ViHSD - Luu et al., IEA/AIE 2021)
     - Dự phòng công khai: tarudesu/ViCTSD (UIT-ViCTSD - Nguyen et al., 2021), uitnlp/vihsd

Cách chạy:
    python prepare_dataset.py
    python prepare_dataset.py --max-per-source 3000
"""

import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd

try:
    from datasets import load_dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


HF_SPLITS_API = "https://datasets-server.huggingface.co/splits"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


# ==============================================================================
# [HÀM 1] Tự động dò tên config & split hợp lệ trên Hugging Face API
# Tác dụng: Tránh lỗi 404 khi mỗi bộ dữ liệu đặt tên config/split khác nhau.
# ==============================================================================
def _discover_config_and_split(dataset_name: str, preferred_split: str = "train") -> Tuple[str, str]:
    """Tự động truy vấn /splits để lấy đúng tên config và split hợp lệ trên Hugging Face."""
    resp = requests.get(HF_SPLITS_API, params={"dataset": dataset_name}, timeout=15)
    resp.raise_for_status()
    splits = resp.json().get("splits", [])
    if not splits:
        raise ValueError(f"Không tìm thấy split nào cho dataset '{dataset_name}'")

    for item in splits:
        if item.get("split") == preferred_split:
            return item["config"], item["split"]
    return splits[0]["config"], splits[0]["split"]


# ==============================================================================
# [HÀM 2] Tải dữ liệu theo từng lô (100 dòng/lần) từ Hugging Face Server API
# Tác dụng: Dùng khi máy chưa cài thư viện `datasets`, chỉ cần `requests`.
# ==============================================================================
def _fetch_via_hf_api(
    dataset_name: str,
    preferred_split: str = "train",
    max_rows: int = 2000,
    batch_size: int = 100,
) -> List[Dict[str, Any]]:
    """Tải dữ liệu qua Hugging Face Datasets Server API với auto-discovery config/split."""
    if not REQUESTS_AVAILABLE:
        raise ImportError("Cần cài 'requests' hoặc 'datasets' để tải dữ liệu.")

    config, split = _discover_config_and_split(dataset_name, preferred_split=preferred_split)

    rows: List[Dict[str, Any]] = []
    offset = 0
    while len(rows) < max_rows:
        length = min(batch_size, max_rows - len(rows))
        resp = requests.get(
            HF_ROWS_API,
            params={
                "dataset": dataset_name,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            },
            timeout=20,
        )
        resp.raise_for_status()
        batch = resp.json().get("rows", [])
        if not batch:
            break
        for item in batch:
            rows.append(item.get("row", {}))
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


# ==============================================================================
# [HÀM 3] Hàm bọc thông minh chọn cách tải tốt nhất
# Tác dụng: Ưu tiên dùng thư viện `datasets`; nếu lỗi thì chuyển sang REST API.
# ==============================================================================
def _load_rows_any(dataset_name: str, max_rows: int) -> List[Dict[str, Any]]:
    """Tải tối đa max_rows từ Hugging Face (thử datasets lib trước, sau đó Datasets Server API)."""
    if HF_DATASETS_AVAILABLE:
        try:
            ds = load_dataset(dataset_name, split="train")
            out = []
            for idx, row in enumerate(ds):
                if idx >= max_rows:
                    break
                out.append(dict(row))
            return out
        except Exception:
            pass
    return _fetch_via_hf_api(dataset_name, preferred_split="train", max_rows=max_rows)


# ==============================================================================
# [HÀM 4] Quy đổi các kiểu nhãn cảm xúc khác nhau về 3 nhãn chuẩn
# Tác dụng: Đưa 0/neg -> negative, 1/neu -> neutral, 2/pos -> positive.
# ==============================================================================
def _normalize_sentiment_label(raw_val: Any) -> Optional[str]:
    if raw_val is None:
        return None
    s = str(raw_val).strip().lower()
    if s in ("0", "neg", "negative", "tiêu cực"):
        return "negative"
    if s in ("1", "neu", "neutral", "trung lập"):
        return "neutral"
    if s in ("2", "pos", "positive", "tích cực"):
        return "positive"
    return None


# ==============================================================================
# [HÀM 5] Tải dữ liệu Cảm xúc (Sentiment) từ các nguồn công khai uy tín
# Tác dụng: Thử lần lượt UIT-VSFC -> Vietnamese-SA -> VN-Comment-Sentiment.
# ==============================================================================
def load_sentiment_corpus(max_rows: int = 3000) -> pd.DataFrame:
    """Tải dữ liệu Sentiment tiếng Việt từ các nguồn công khai uy tín."""
    candidates = [
        ("uitnlp/vietnamese_students_feedback", "UIT-VSFC (uitnlp/vietnamese_students_feedback)"),
        ("h-i-e-u/vietnamese-SA-dataset", "Vietnamese-SA (h-i-e-u/vietnamese-SA-dataset)"),
        ("minhtoan/vietnamese-comment-sentiment", "VN-Comment-Sentiment (minhtoan/vietnamese-comment-sentiment)"),
    ]

    last_err = None
    for repo_id, source_label in candidates:
        try:
            raw_rows = _load_rows_any(repo_id, max_rows=max_rows)
            records = []
            for r in raw_rows:
                txt = (
                    r.get("sentence")
                    or r.get("text")
                    or r.get("comment")
                    or r.get("content")
                    or ""
                )
                txt = str(txt).strip()
                lbl = _normalize_sentiment_label(
                    r.get("sentiment") if "sentiment" in r else r.get("label")
                )
                if txt and lbl:
                    records.append({
                        "text": txt,
                        "sentiment": lbl,
                        "toxic": 0,
                        "source": source_label,
                    })
            if records:
                return pd.DataFrame(records)
        except Exception as exc:
            last_err = exc
            continue

    raise RuntimeError(f"Không thể tải nguồn Sentiment nào. Lỗi cuối: {last_err}")


# ==============================================================================
# [HÀM 6] Tải dữ liệu Độc hại (Toxic/Hate Speech) từ Hugging Face / GitHub
# Tác dụng: Chuẩn hóa tên cột về chữ thường, gán nhãn toxic (0/1) & source.
# ==============================================================================
def load_toxic_corpus(max_rows: int = 3000) -> pd.DataFrame:
    """Tải dữ liệu Toxic / Hate Speech tiếng Việt từ các nguồn công khai uy tín."""
    def _parse_toxic_rows(raw_rows: List[Dict[str, Any]], source_label: str) -> List[Dict[str, Any]]:
        records = []
        for raw_r in raw_rows:
            r = {str(k).strip().lower(): v for k, v in raw_r.items()}
            txt = (
                r.get("free_text")
                or r.get("comment")
                or r.get("sentence")
                or r.get("text")
                or r.get("content")
                or ""
            )
            txt = str(txt).strip()
            if len(txt) < 4:
                continue

            if "label_id" in r and r["label_id"] is not None:
                is_tox = 1 if str(r["label_id"]).strip() in ("1", "2", "offensive", "hate") else 0
            elif "toxicity" in r and r["toxicity"] is not None:
                is_tox = 1 if str(r["toxicity"]).strip() in ("1", "true", "toxic") else 0
            elif "toxic" in r and r["toxic"] is not None:
                is_tox = 1 if str(r["toxic"]).strip() in ("1", "true", "toxic") else 0
            elif "label" in r and r["label"] is not None:
                val = str(r["label"]).strip().lower()
                is_tox = 1 if val in ("1", "2", "offensive", "hate", "toxic") else 0
            else:
                continue

            records.append({
                "text": txt,
                "sentiment": "negative" if is_tox == 1 else "neutral",
                "toxic": is_tox,
                "source": source_label,
            })
        return records

    # 1. Thử các nguồn công khai trên Hugging Face (không gated)
    hf_candidates = [
        ("visolex/ViHSD", "ViHSD (visolex/ViHSD)"),
        ("tarudesu/ViCTSD", "UIT-ViCTSD (tarudesu/ViCTSD)"),
    ]
    errors = []
    for repo_id, source_label in hf_candidates:
        try:
            raw_rows = _load_rows_any(repo_id, max_rows=max_rows)
            records = _parse_toxic_rows(raw_rows, source_label)
            if records:
                return pd.DataFrame(records)
        except Exception as exc:
            errors.append(f"{repo_id}: {exc}")

    # 2. Dự phòng tải trực tiếp CSV từ GitHub chính thức của UIT-ViCTSD (tarudesu/ViCTSD)
    for branch in ("main", "master"):
        csv_url = f"https://raw.githubusercontent.com/tarudesu/ViCTSD/{branch}/ViCTSD_train.csv"
        try:
            df_gh = pd.read_csv(csv_url).head(max_rows)
            records = _parse_toxic_rows(
                df_gh.to_dict(orient="records"),
                "UIT-ViCTSD (github.com/tarudesu/ViCTSD)",
            )
            if records:
                return pd.DataFrame(records)
        except Exception as exc:
            errors.append(f"{csv_url}: {exc}")

    raise RuntimeError("Không thể tải nguồn Toxic. Chi tiết: " + " | ".join(errors))


# ==============================================================================
# [HÀM 7] Hàm chính: Hợp nhất dữ liệu thật + dữ liệu mẫu, khử trùng & lưu CSV
# Tác dụng: Tạo ra file `data/dataset_real.csv` (chuẩn UTF-8 BOM mở đẹp Excel).
# ==============================================================================
def build_real_dataset(
    output_path: str = "data/dataset_real.csv",
    max_per_source: int = 3000,
    include_sample_path: Optional[str] = "data/sample_data.csv",
) -> pd.DataFrame:
    """
    Tải dữ liệu thật (Sentiment + Toxic), gộp với dữ liệu mẫu (nếu có),
    khử trùng lặp và lưu thành file CSV chuẩn có cột `source`.
    """
    parts: List[pd.DataFrame] = []

    print(f"Đang tải dữ liệu Sentiment thật (tối đa {max_per_source} mẫu)...")
    sent_df = load_sentiment_corpus(max_rows=max_per_source)
    print(f" -> Đã tải {len(sent_df)} mẫu từ {sent_df['source'].iloc[0]}.")
    parts.append(sent_df)

    print(f"Đang tải dữ liệu Toxic thật (tối đa {max_per_source} mẫu)...")
    tox_df = load_toxic_corpus(max_rows=max_per_source)
    print(f" -> Đã tải {len(tox_df)} mẫu từ {tox_df['source'].iloc[0]}.")
    parts.append(tox_df)

    if include_sample_path and os.path.exists(include_sample_path):
        sample_df = pd.read_csv(include_sample_path)
        if "source" not in sample_df.columns:
            sample_df["source"] = "Local Curated (data/sample_data.csv)"
        parts.append(sample_df[["text", "sentiment", "toxic", "source"]])

    full_df = pd.concat(parts, ignore_index=True)
    full_df["text"] = full_df["text"].astype(str).str.strip()
    full_df = full_df[full_df["text"].str.len() >= 3]
    full_df = (
        full_df.drop_duplicates(subset=["text"])
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Đã lưu bộ dữ liệu thật ({len(full_df)} mẫu) tại: {output_path}")
    print("Phân bố theo nguồn:\n", full_df["source"].value_counts())
    print("Phân bố cảm xúc:\n", full_df["sentiment"].value_counts())
    print("Phân bố toxic:\n", full_df["toxic"].value_counts())
    return full_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải dữ liệu thật tiếng Việt từ Hugging Face")
    parser.add_argument("--output", default="data/dataset_real.csv", help="Đường dẫn file CSV đầu ra")
    parser.add_argument("--max-per-source", type=int, default=3000, help="Số mẫu tối đa mỗi nguồn")
    args = parser.parse_args()
    build_real_dataset(output_path=args.output, max_per_source=args.max_per_source)
