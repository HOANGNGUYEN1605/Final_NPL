# -*- coding: utf-8 -*-
"""
app.py - Giao diện Web (Streamlit) cho Đồ án NLP Tiếng Việt (VKU)
==================================================================
Tích hợp đầy đủ:
  - Tab 1: Kiểm tra Bình luận + So sánh Mô hình + Giải thích (XAI) + Lịch sử
  - Tab 2: Phân tích Hàng loạt từ file CSV / Excel + WordCloud + Tải kết quả
  - Tab 3: Tìm kiếm bình luận tương đồng (Lab 10 - Cosine Similarity)
  - Tab 4: Thu thập & Phân tích văn bản trực tiếp từ URL Web (Lab 02)
  - Tab 5: Trợ lý Chatbot kiểm duyệt hội thoại (Lab 09 - Intent + Slot + State)
  - Tab 6: Thống kê Dữ liệu & Đánh giá Mô hình (Lab 06–07)

Chạy ứng dụng web:
    streamlit run app.py
"""

import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from preprocessing import VietnameseTextPreprocessor
from feature_extraction import compare_pipelines, run_controlled_experiments
from toxic_detector import ToxicDetector
from embeddings_and_search import CommentRetrievalEngine
from web_crawler import fetch_and_extract_sentences
from chatbot_assistant import NLPAssistantBot
from deep_learning_models import ViElectraSentimentClassifier, TRANSFORMERS_AVAILABLE
from prepare_dataset import build_real_dataset

# ------------------------------------------------------------------------------
# Cấu hình trang
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Vietnamese Sentiment & Toxic NLP",
    page_icon="🇻🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------------------
# Custom CSS — Giao diện Dashboard hiện đại (Indigo / Slate)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Nền tổng thể & khoảng cách */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 4rem !important;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #4338ca 100%);
        color: #f8fafc;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(30, 27, 75, 0.22);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-banner h1 {
        margin: 0 0 0.4rem 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0 0 0.9rem 0;
        color: #cbd5e1;
        font-size: 0.95rem;
    }
    .tech-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .tech-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #e0e7ff;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #4f46e5;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }

    /* Tabs dạng Pill hiện đại */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #f1f5f9;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4f46e5 !important;
        color: #ffffff !important;
        box-shadow: 0 2px 6px rgba(79, 70, 229, 0.3);
    }

    /* XAI Token Chips */
    .xai-chip-pos {
        display: inline-block;
        background: #ecfdf5;
        color: #065f46;
        border: 1px solid #a7f3d0;
        padding: 4px 10px;
        border-radius: 999px;
        margin: 3px 4px 3px 0;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .xai-chip-neg {
        display: inline-block;
        background: #fef2f2;
        color: #991b1b;
        border: 1px solid #fecaca;
        padding: 4px 10px;
        border-radius: 999px;
        margin: 3px 4px 3px 0;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

REAL_DATA_PATH = "data/dataset_real.csv"
SAMPLE_DATA_PATH = "data/sample_data.csv"
DATA_PATH = REAL_DATA_PATH if os.path.exists(REAL_DATA_PATH) else SAMPLE_DATA_PATH
PIPELINE_PATH = "models/sentiment_pipeline.pkl"
VIELECTRA_DIR = "models/vielectra_sentiment"
PREDICTIONS_PATH = "outputs/predictions.csv"
CONFIDENCE_THRESHOLD = 0.45

LABEL_MAP = {
    "positive": "TÍCH CỰC (Positive) 😊",
    "negative": "TIÊU CỰC (Negative) 😠",
    "neutral": "TRUNG LẬP (Neutral) 😐",
}


# ==============================================================================
# [HÀM KHỞI TẠO & CACHE] Nạp dữ liệu, Tiền xử lý, ToxicDetector, 4 Mô hình & Search Engine
# Dùng @st.cache_resource để chỉ chạy 1 lần khi mở web, giúp thao tác cực nhanh.
# ==============================================================================
@st.cache_resource
def load_resources():
    """Khởi tạo và cache các module NLP + bộ nhiều mô hình để so sánh."""
    preprocessor = VietnameseTextPreprocessor()
    toxic_detector = ToxicDetector()

    if not os.path.exists(DATA_PATH):
        return preprocessor, toxic_detector, {}, None, None, None

    df = pd.read_csv(DATA_PATH)
    prep_results = preprocessor.batch_preprocess(df["text"].tolist(), build_vocab=True)
    df["tokens"] = [r["tokens_stemmed"] for r in prep_results]
    df["final_text"] = [r["final_text"] for r in prep_results]

    # 1. Logistic Regression (char_wb) - mô hình chính
    if os.path.exists(PIPELINE_PATH):
        lr_pipe = joblib.load(PIPELINE_PATH)
    else:
        lr_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), max_features=5000, sublinear_tf=True
            )),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        lr_pipe.fit(df["final_text"], df["sentiment"])
        os.makedirs("models", exist_ok=True)
        joblib.dump(lr_pipe, PIPELINE_PATH)

    # 2. Word-level Logistic Regression (dùng cho Explainable AI từ khóa dễ đọc)
    word_lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    word_lr_pipe.fit(df["final_text"], df["sentiment"])

    # 3. LinearSVC (Calibrated để có predict_proba)
    svm_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=3)),
    ])
    svm_pipe.fit(df["final_text"], df["sentiment"])

    # 4. Multinomial Naive Bayes
    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    nb_pipe.fit(df["final_text"], df["sentiment"])

    models_dict = {
        "Logistic Regression (Char N-gram)": lr_pipe,
        "Logistic Regression (Word N-gram)": word_lr_pipe,
        "LinearSVC Balanced": svm_pipe,
        "Multinomial Naive Bayes": nb_pipe,
    }

    # 5. Nếu đã fine-tune viELECTRA (Lab 12), nạp thêm để so sánh
    vielectra_model = None
    if TRANSFORMERS_AVAILABLE and os.path.exists(VIELECTRA_DIR):
        try:
            vielectra_model = ViElectraSentimentClassifier.load(VIELECTRA_DIR)
        except Exception:
            vielectra_model = None

    retrieval_engine = CommentRetrievalEngine(ngram_range=(1, 2)).build_index(
        df, text_fields=("text",)
    )
    return preprocessor, toxic_detector, models_dict, vielectra_model, retrieval_engine, df


# ==============================================================================
# [HÀM XAI] Giải thích từ khóa nào kéo mô hình dự đoán về nhãn đích
# Cách tính: Giá trị TF-IDF của từ trong câu × trọng số coef_ của Logistic Regression.
# ==============================================================================
def explain_word_contributions(word_lr_pipe: Pipeline, cleaned_text: str, target_label: str, top_k: int = 6):
    """Giải thích các từ/cụm từ đóng góp lớn nhất vào quyết định dự đoán (Explainable AI)."""
    vec = word_lr_pipe.named_steps["tfidf"]
    clf = word_lr_pipe.named_steps["clf"]
    classes = list(clf.classes_)
    if target_label not in classes:
        return []
    cls_idx = classes.index(target_label)
    X_vec = vec.transform([cleaned_text])
    feature_names = vec.get_feature_names_out()
    coefs = clf.coef_[cls_idx]

    nonzero_idx = X_vec.nonzero()[1]
    contribs = []
    for idx in nonzero_idx:
        score = float(X_vec[0, idx] * coefs[idx])
        contribs.append((feature_names[idx], round(score, 4)))
    contribs.sort(key=lambda x: abs(x[1]), reverse=True)
    return contribs[:top_k]


(
    preprocessor,
    toxic_detector,
    models_dict,
    vielectra_model,
    retrieval_engine,
    df_corpus,
) = load_resources()

# ------------------------------------------------------------------------------
# Hero Header & Sidebar
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🇻🇳 Hệ Thống Phân Tích Cảm Xúc & Phát Hiện Bình Luận Độc Hại</h1>
        <p>Đồ án Xử lý Ngôn ngữ Tự nhiên (VKU) — Quy trình chuẩn từ Tiền xử lý đến Học máy, Học sâu & Transformer</p>
        <div class="tech-pills">
            <span class="tech-pill">underthesea</span>
            <span class="tech-pill">Web Crawler</span>
            <span class="tech-pill">TF-IDF Pipeline</span>
            <span class="tech-pill">Word2Vec</span>
            <span class="tech-pill">Cosine Search</span>
            <span class="tech-pill">AI Chatbot</span>
            <span class="tech-pill">TextCNN / LSTM & viELECTRA</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if df_corpus is None or not models_dict:
    st.error(f"Không tìm thấy dữ liệu mẫu tại `{DATA_PATH}`. Hãy chạy từ thư mục `Final_NLP/`.")
    st.stop()

with st.sidebar:
    st.markdown("### ⚙️ Bảng Điều Khiển")
    st.info(
        f"**Dữ liệu:** `{len(df_corpus):,}` bình luận\n\n"
        f"**Từ vựng:** `{len(preprocessor.vocabulary):,}` tokens\n\n"
        f"**Mô hình sẵn sàng:** `{len(models_dict) + (1 if vielectra_model else 0)}`"
    )
    CONFIDENCE_THRESHOLD = st.slider(
        "Ngưỡng tin cậy Fallback:",
        min_value=0.30,
        max_value=0.75,
        value=0.45,
        step=0.05,
        help="Nếu độ tin cậy dự đoán thấp hơn ngưỡng này, hệ thống sẽ cảnh báo Fallback.",
    )

default_pipeline = models_dict["Logistic Regression (Char N-gram)"]
word_explain_pipeline = models_dict["Logistic Regression (Word N-gram)"]

# ------------------------------------------------------------------------------
# Tabs chính
# ------------------------------------------------------------------------------
tab_predict, tab_batch, tab_search, tab_web, tab_eval = st.tabs([
    "📝 Kiểm tra Bình luận",
    "📂 Phân tích Hàng loạt (CSV/Excel)",
    "🔍 Tìm tương đồng",
    "🌐 Thu thập từ Link Web",
    "📊 Dữ liệu & Đánh giá",
])

# ==============================================================================
# TAB 1: DỰ ĐOÁN CẢM XÚC, SO SÁNH MÔ HÌNH, XAI & LỊCH SỬ
# ==============================================================================
with tab_predict:
    st.subheader("Nhập bình luận tiếng Việt để kiểm tra")

    sample_options = {
        "-- Chọn nhanh câu mẫu --": "",
        "👍 Tích cực (teencode)": "Sp này mk mua lần 2 rồi, chất lượng quá tốt luôn 😍 ship nhanh nữa!",
        "👎 Tiêu cực": "Hàng kém chất lượng ko như quảng cáo, giao chậm quá trời!!",
        "😐 Trung lập": "Hàng tạm ổn, đóng gói bình thường, giá cũng được.",
        "⚠️ Độc hại (Toxic)": "Mày ngu vừa thôi con ch*, làm ăn như lừa đảo!",
        "❓ Mơ hồ (Fallback)": "Hôm nay trời mưa to quá.",
    }

    col_sel, col_mod = st.columns([2, 2])
    with col_sel:
        selected_sample = st.selectbox("Chọn nhanh ví dụ mẫu:", list(sample_options.keys()))
    with col_mod:
        model_choice = st.selectbox("Chọn mô hình dự đoán chính:", list(models_dict.keys()))

    default_text = sample_options[selected_sample] if selected_sample != "-- Chọn nhanh câu mẫu --" else ""
    user_text = st.text_area(
        "Nội dung bình luận:",
        value=default_text,
        height=100,
        placeholder="Nhập bình luận tiếng Việt (hỗ trợ teencode, emoji, từ viết tắt)...",
    )

    col_btn, col_cmp, _ = st.columns([1.2, 1.8, 2])
    analyze_clicked = col_btn.button("🚀 Phân tích ngay", type="primary", use_container_width=True)
    compare_all = col_cmp.checkbox("⚖️ So sánh tất cả mô hình trên câu này", value=True)

    if analyze_clicked:
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích.")
        else:
            active_pipe = models_dict[model_choice]
            prep_res = preprocessor.preprocess(user_text)
            ling_res = preprocessor.analyze_linguistic_features(user_text)
            cleaned = prep_res["final_text"]

            probs = active_pipe.predict_proba([cleaned])[0]
            classes = list(active_pipe.classes_)
            best_idx = int(probs.argmax())
            pred_label = classes[best_idx]
            confidence = float(probs[best_idx])
            is_uncertain = confidence < CONFIDENCE_THRESHOLD

            toxic_res = toxic_detector.rule_based_detect(user_text)
            tox_score = float(toxic_res.get("score", toxic_res.get("toxicity_score", 0.0)))
            matched_kws = toxic_res.get("matched_kw", toxic_res.get("matched_keywords", []))

            # Lưu lịch sử kiểm tra
            if "predict_history" not in st.session_state:
                st.session_state["predict_history"] = []
            st.session_state["predict_history"].insert(0, {
                "Thời gian": datetime.now().strftime("%H:%M:%S"),
                "Bình luận": user_text[:80] + ("..." if len(user_text) > 80 else ""),
                "Mô hình": model_choice,
                "Cảm xúc": "fallback" if is_uncertain else pred_label,
                "Độ tin cậy": f"{confidence:.1%}",
                "Toxic": "CÓ ⚠️" if toxic_res["is_toxic"] else "Không",
            })

            st.divider()
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Cảm xúc dự đoán**")
                if is_uncertain:
                    st.warning(f"FALLBACK / CHƯA CHẮC CHẮN\n(Gần nhất: {LABEL_MAP.get(pred_label, pred_label)})")
                elif pred_label == "positive":
                    st.success(LABEL_MAP[pred_label])
                elif pred_label == "negative":
                    st.error(LABEL_MAP[pred_label])
                else:
                    st.info(LABEL_MAP.get(pred_label, pred_label))

            with c2:
                st.metric("Độ tin cậy (Confidence)", f"{confidence:.1%}")
                st.progress(min(max(confidence, 0.0), 1.0))

            with c3:
                st.metric(
                    "Mức độ Độc hại (Toxic)",
                    "CÓ VI PHẠM ⚠️" if toxic_res["is_toxic"] else "AN TOÀN ✅",
                    delta=f"Điểm: {tox_score:.2f} / 1.00",
                    delta_color="inverse" if toxic_res["is_toxic"] else "normal",
                )
                st.progress(min(max(tox_score, 0.0), 1.0))

            if matched_kws:
                st.error(f"**Từ khóa vi phạm phát hiện:** `{', '.join(matched_kws)}`")

            # Giải thích từ khóa ảnh hưởng (Explainable AI) dạng Token Chips
            contribs = explain_word_contributions(word_explain_pipeline, cleaned, pred_label)
            if contribs:
                st.markdown("**💡 Giải thích mô hình (Top từ ngữ ảnh hưởng tới nhãn dự đoán):**")
                chips_html = ""
                for tok, weight in contribs:
                    sign = "+" if weight >= 0 else ""
                    css_cls = "xai-chip-pos" if weight >= 0 else "xai-chip-neg"
                    chips_html += f'<span class="{css_cls}">{tok} ({sign}{weight:.3f})</span>'
                st.markdown(chips_html, unsafe_allow_html=True)

            # So sánh nhiều mô hình
            if compare_all:
                st.markdown("**⚖️ So sánh dự đoán giữa các mô hình:**")
                cmp_rows = []
                for m_name, m_pipe in models_dict.items():
                    m_probs = m_pipe.predict_proba([cleaned])[0]
                    m_classes = list(m_pipe.classes_)
                    m_idx = int(m_probs.argmax())
                    cmp_rows.append({
                        "Mô hình": m_name,
                        "Nhãn dự đoán": LABEL_MAP.get(m_classes[m_idx], m_classes[m_idx]),
                        "Độ tin cậy": f"{float(m_probs[m_idx]):.1%}",
                    })
                if vielectra_model is not None:
                    v_lbl, v_conf = vielectra_model.predict(user_text)
                    cmp_rows.append({
                        "Mô hình": "viELECTRA Transformer",
                        "Nhãn dự đoán": LABEL_MAP.get(v_lbl, v_lbl),
                        "Độ tin cậy": f"{v_conf:.1%}",
                    })
                st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

            with st.expander("🔎 Chi tiết Tiền xử lý & Phân tích ngôn ngữ"):
                st.write("**1. Chuẩn hóa Teencode:**", prep_res["teencode_normalized"])
                st.write("**2. Tokens sau tách từ:**", prep_res["tokens"])
                st.write("**3. Văn bản cuối đưa vào Model (`final_text`):**", f"`{cleaned}`")
                st.write("**4. POS Tagging (`underthesea`):**", ling_res["pos_tags"])
                prob_df = pd.DataFrame({
                    "Nhãn": [LABEL_MAP.get(c, c) for c in classes],
                    "Xác suất": [round(float(p), 4) for p in probs],
                })
                st.bar_chart(prob_df.set_index("Nhãn"))

    if st.session_state.get("predict_history"):
        st.divider()
        col_h1, col_h2 = st.columns([4, 1])
        col_h1.markdown("**🕒 Lịch sử kiểm tra trong phiên**")
        if col_h2.button("🗑️ Xóa lịch sử"):
            st.session_state["predict_history"] = []
            st.rerun()
        st.dataframe(
            pd.DataFrame(st.session_state["predict_history"]),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 2: PHÂN TÍCH HÀNG LOẠT (UPLOAD CSV / EXCEL)
# ==============================================================================
with tab_batch:
    st.subheader("Upload file CSV / Excel để phân tích hàng loạt bình luận")
    st.caption(
        "Hỗ trợ tệp `.csv` hoặc `.xlsx` chứa cột bình luận. "
        "Hệ thống tự động phân loại cảm xúc, chấm điểm Toxic, vẽ WordCloud và xuất báo cáo."
    )

    col_up, col_sample = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Chọn file dữ liệu (.csv, .xlsx):",
            type=["csv", "xlsx"],
            key="batch_uploader",
        )
    with col_sample:
        st.markdown("**Chưa có file test?**")
        sample_csv_bytes = df_corpus[["text"]].head(20).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Tải file CSV mẫu (20 dòng)",
            data=sample_csv_bytes,
            file_name="sample_comments_test.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                try:
                    df_up = pd.read_csv(uploaded_file, encoding="utf-8-sig")
                except UnicodeDecodeError:
                    uploaded_file.seek(0)
                    df_up = pd.read_csv(uploaded_file, encoding="latin1")
            else:
                df_up = pd.read_excel(uploaded_file)
        except Exception as exc:
            st.error(f"Không thể đọc file: {exc}")
            df_up = None

        if df_up is not None and not df_up.empty:
            st.write(f"Đã nạp **{len(df_up)} dòng** từ `{uploaded_file.name}`.")
            preferred_cols = ["text", "comment", "content", "noi_dung", "binh_luan"]
            default_idx = 0
            for idx, col_name in enumerate(df_up.columns):
                if str(col_name).strip().lower() in preferred_cols:
                    default_idx = idx
                    break

            text_col = st.selectbox(
                "Chọn cột chứa nội dung bình luận:",
                options=list(df_up.columns),
                index=default_idx,
            )

            if st.button("🚀 Chạy phân tích hàng loạt", type="primary", key="btn_batch_run"):
                raw_texts = df_up[text_col].fillna("").astype(str).tolist()
                with st.spinner(f"Đang phân tích {len(raw_texts)} bình luận..."):
                    prep_batch = preprocessor.batch_preprocess(raw_texts, build_vocab=False)
                    cleaned_batch = [r["final_text"] for r in prep_batch]

                    probs_mat = default_pipeline.predict_proba(cleaned_batch)
                    classes_list = list(default_pipeline.classes_)
                    best_indices = probs_mat.argmax(axis=1)

                    sent_preds, conf_scores = [], []
                    for row_idx, cls_idx in enumerate(best_indices):
                        conf = float(probs_mat[row_idx, cls_idx])
                        lbl = classes_list[cls_idx]
                        sent_preds.append("fallback" if conf < CONFIDENCE_THRESHOLD else lbl)
                        conf_scores.append(round(conf, 4))

                    toxic_flags, toxic_scores, toxic_reasons = [], [], []
                    for txt in raw_texts:
                        t_res = toxic_detector.rule_based_detect(txt)
                        toxic_flags.append(bool(t_res["is_toxic"]))
                        toxic_scores.append(float(t_res.get("score", 0.0)))
                        toxic_reasons.append(", ".join(t_res.get("matched_kw", [])))

                    res_df = df_up.copy()
                    res_df["pred_sentiment"] = sent_preds
                    res_df["confidence"] = conf_scores
                    res_df["is_toxic"] = toxic_flags
                    res_df["toxic_score"] = toxic_scores
                    res_df["toxic_keywords"] = toxic_reasons
                    res_df["tokens_clean"] = cleaned_batch
                    st.session_state["batch_result_df"] = res_df

            if "batch_result_df" in st.session_state:
                res_df = st.session_state["batch_result_df"]
                total_n = len(res_df)
                pos_n = int((res_df["pred_sentiment"] == "positive").sum())
                neg_n = int((res_df["pred_sentiment"] == "negative").sum())
                neu_n = int((res_df["pred_sentiment"] == "neutral").sum())
                tox_n = int(res_df["is_toxic"].sum())

                st.divider()
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Tổng bình luận", total_n)
                k2.metric("Tích cực 😊", f"{pos_n} ({pos_n / total_n:.1%})")
                k3.metric("Tiêu cực 😠", f"{neg_n} ({neg_n / total_n:.1%})")
                k4.metric("Trung lập 😐", f"{neu_n} ({neu_n / total_n:.1%})")
                k5.metric("Độc hại ⚠️", f"{tox_n} ({tox_n / total_n:.1%})")

                ch_col, wc_col = st.columns(2)
                with ch_col:
                    st.markdown("**Biểu đồ phân bố cảm xúc**")
                    st.bar_chart(res_df["pred_sentiment"].value_counts())

                with wc_col:
                    st.markdown("**WordCloud từ khóa nổi bật**")
                    all_clean = " ".join(res_df["tokens_clean"].fillna("").astype(str).tolist()).strip()
                    if all_clean:
                        try:
                            from wordcloud import WordCloud
                            import matplotlib.pyplot as plt

                            wc = WordCloud(
                                width=600, height=320, background_color="white", colormap="viridis"
                            ).generate(all_clean)
                            fig, ax = plt.subplots(figsize=(6, 3.2))
                            ax.imshow(wc, interpolation="bilinear")
                            ax.axis("off")
                            st.pyplot(fig)
                        except ImportError:
                            st.info("Cài `wordcloud` và `matplotlib` để xem WordCloud.")

                filter_opt = st.radio(
                    "Lọc hiển thị:",
                    ["Tất cả", "Chỉ bình luận Toxic ⚠️", "Chỉ Tiêu cực 😠", "Chỉ Tích cực 😊"],
                    horizontal=True,
                )
                view_df = res_df
                if filter_opt == "Chỉ bình luận Toxic ⚠️":
                    view_df = res_df[res_df["is_toxic"] == True]
                elif filter_opt == "Chỉ Tiêu cực 😠":
                    view_df = res_df[res_df["pred_sentiment"] == "negative"]
                elif filter_opt == "Chỉ Tích cực 😊":
                    view_df = res_df[res_df["pred_sentiment"] == "positive"]

                display_cols = [
                    c for c in [
                        text_col, "pred_sentiment", "confidence",
                        "is_toxic", "toxic_score", "toxic_keywords"
                    ] if c in view_df.columns
                ]
                st.dataframe(view_df[display_cols], use_container_width=True, hide_index=True)

                out_csv = res_df.drop(columns=["tokens_clean"], errors="ignore").to_csv(
                    index=False
                ).encode("utf-8-sig")
                st.download_button(
                    label="📥 Tải xuống toàn bộ kết quả (.csv)",
                    data=out_csv,
                    file_name="sentiment_toxic_results.csv",
                    mime="text/csv",
                )

# ==============================================================================
# TAB 3: TÌM KIẾM TƯƠNG ĐỒNG (LAB 10)
# ==============================================================================
with tab_search:
    st.subheader("Tìm kiếm bình luận tương đồng bằng TF-IDF + Cosine Similarity")
    query = st.text_input(
        "Nhập từ khóa hoặc câu bình luận cần tra cứu:",
        value="giao hàng chậm, chất lượng kém",
    )
    col_k, col_sent = st.columns(2)
    top_k = col_k.slider("Số kết quả (Top-K)", min_value=1, max_value=15, value=5)
    sent_filter = col_sent.selectbox("Lọc theo cảm xúc", ["Tất cả", "positive", "negative", "neutral"])

    if st.button("🔍 Tìm kiếm", key="btn_search"):
        if not query.strip():
            st.warning("Vui lòng nhập truy vấn tìm kiếm.")
        else:
            filt = None if sent_filter == "Tất cả" else sent_filter
            hits = retrieval_engine.search(query, top_k=top_k, sentiment=filt)
            if hits.empty:
                st.info("Không tìm thấy bình luận phù hợp.")
            else:
                st.dataframe(hits, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: THU THẬP & PHÂN TÍCH TỪ LINK WEB (LAB 02)
# ==============================================================================
with tab_web:
    st.subheader("Thu thập & Phân tích cảm xúc trực tiếp từ URL Web")
    st.caption(
        "Sử dụng `requests` + `BeautifulSoup` để tải HTML, làm sạch thẻ rác và tách câu để phân tích."
    )
    url_input = st.text_input(
        "Nhập đường dẫn bài viết / trang web (http:// hoặc https://):",
        placeholder="https://vnexpress.net/...",
    )
    max_sents = st.slider("Số câu tối đa trích xuất:", min_value=5, max_value=40, value=15)

    if st.button("🌐 Tải & Phân tích trang web", type="primary", key="btn_crawl"):
        with st.spinner("Đang tải và làm sạch nội dung trang web..."):
            crawl_res = fetch_and_extract_sentences(url_input, max_sentences=max_sents)

        if not crawl_res["ok"]:
            st.error(crawl_res["error"])
        else:
            st.success(f"**Tiêu đề trang:** {crawl_res['title']} ({len(crawl_res['sentences'])} câu)")
            sents = crawl_res["sentences"]
            prep_web = preprocessor.batch_preprocess(sents, build_vocab=False)
            cleaned_web = [r["final_text"] for r in prep_web]
            probs_web = default_pipeline.predict_proba(cleaned_web)
            classes_web = list(default_pipeline.classes_)

            web_rows = []
            for idx, s in enumerate(sents):
                c_idx = int(probs_web[idx].argmax())
                t_res = toxic_detector.rule_based_detect(s)
                web_rows.append({
                    "Câu trích xuất": s,
                    "Cảm xúc": classes_web[c_idx],
                    "Độ tin cậy": f"{float(probs_web[idx, c_idx]):.1%}",
                    "Toxic": "CÓ ⚠️" if t_res["is_toxic"] else "An toàn",
                })
            web_df = pd.DataFrame(web_rows)
            st.bar_chart(web_df["Cảm xúc"].value_counts())
            st.dataframe(web_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 5: EDA & ĐÁNH GIÁ MÔ HÌNH (LAB 06-07)
# ==============================================================================
with tab_eval:
    st.subheader("Thống kê dữ liệu & So sánh mô hình (Không rò rỉ dữ liệu)")

    m1, m2, m3 = st.columns(3)
    m1.metric("Tổng số mẫu", len(df_corpus))
    m2.metric("Bình luận Toxic", int(df_corpus["toxic"].sum()))
    m3.metric("Kích thước Vocabulary", len(preprocessor.vocabulary))

    col_chart, col_data = st.columns([1, 2])
    with col_chart:
        st.markdown("**Phân bố nhãn cảm xúc**")
        st.bar_chart(df_corpus["sentiment"].value_counts())
    with col_data:
        st.markdown(f"**Xem trước tập dữ liệu (`{DATA_PATH}`)**")
        preview_cols = [c for c in ["text", "sentiment", "toxic", "source"] if c in df_corpus.columns]
        st.dataframe(df_corpus[preview_cols].head(10), use_container_width=True)

    if "source" in df_corpus.columns:
        st.markdown("**📚 Thống kê theo nguồn dữ liệu:**")
        src_df = df_corpus["source"].value_counts().reset_index()
        src_df.columns = ["Nguồn dữ liệu", "Số lượng mẫu"]
        st.dataframe(src_df, use_container_width=True, hide_index=True)

    with st.expander("📥 Tải & Nâng cấp Nguồn Dữ liệu Thật (UIT-VSFC & ViHSD từ Hugging Face)"):
        st.markdown(
            "- **UIT-VSFC** (`uitnlp/vietnamese_students_feedback`): Bộ dữ liệu phản hồi sinh viên ĐH CNTT TP.HCM (Nguyen et al., KSE 2018).\n"
            "- **ViHSD** (`uitnlp/vihsd`): Bộ dữ liệu bình luận mạng xã hội tiếng Việt gán nhãn độc hại/thù địch (Luu et al., IEA/AIE 2021)."
        )
        max_per_src = st.slider("Số mẫu tối đa tải từ mỗi nguồn:", 500, 5000, 3000, step=500)
        if st.button("⬇️ Tải dữ liệu thật & Huấn luyện lại mô hình", type="primary"):
            try:
                with st.spinner("Đang tải dữ liệu thật từ Hugging Face (UIT-VSFC + ViHSD)..."):
                    new_df = build_real_dataset(
                        output_path=REAL_DATA_PATH,
                        max_per_source=max_per_src,
                        include_sample_path=SAMPLE_DATA_PATH,
                    )
                if os.path.exists(PIPELINE_PATH):
                    os.remove(PIPELINE_PATH)
                st.cache_resource.clear()
                st.success(f"Đã tải xong {len(new_df):,} mẫu dữ liệu thật! Đang nạp lại mô hình...")
                st.rerun()
            except Exception as exc:
                st.error(f"Lỗi khi tải dữ liệu: {exc}")

    st.divider()
    if st.button("⚙️ Chạy Cross-Validation & Controlled Experiments"):
        with st.spinner("Đang chạy 5-Fold Stratified Cross-Validation..."):
            cmp_df = compare_pipelines(
                df_corpus["final_text"], df_corpus["sentiment"], cv=5, ngram_range=(1, 2), verbose=False
            )
            X_tr, X_te, y_tr, y_te = train_test_split(
                df_corpus["final_text"],
                df_corpus["sentiment"],
                test_size=0.2,
                stratify=df_corpus["sentiment"],
                random_state=42,
            )
            exp_df = run_controlled_experiments(
                X_tr, y_tr, X_te, y_te, save_predictions_path=PREDICTIONS_PATH
            )

        st.markdown("**1. Bảng so sánh các mô hình (5-Fold CV — Pipeline)**")
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        st.markdown("**2. Thực nghiệm có kiểm soát trên tập Test**")
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

        if os.path.exists(PREDICTIONS_PATH):
            st.markdown("**3. Phân tích lỗi (`outputs/predictions.csv`)**")
            err_df = pd.read_csv(PREDICTIONS_PATH)
            st.dataframe(err_df[err_df["is_error"] == True], use_container_width=True, hide_index=True)


# ==============================================================================
# FLOATING AI CHATBOT BUBBLE (GÓC DƯỚI BÊN PHẢI — LAB 09)
# ==============================================================================
st.markdown(
    """
    <style>
    /* Ghim nút bong bóng Chat AI ở góc dưới bên phải màn hình */
    div[data-testid="stPopover"] {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        z-index: 9999 !important;
        width: auto !important;
    }
    div[data-testid="stPopover"] > button {
        width: 60px !important;
        height: 60px !important;
        border-radius: 50% !important;
        background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
        color: #ffffff !important;
        font-size: 26px !important;
        border: none !important;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25) !important;
        transition: transform 0.2s ease !important;
        padding: 0 !important;
    }
    div[data-testid="stPopover"] > button:hover {
        transform: scale(1.08) !important;
    }
    /* Ẩn mũi tên nhỏ mặc định của popover button nếu có */
    div[data-testid="stPopover"] > button svg {
        display: none !important;
    }
    /* Định dạng khung popup chat rộng vừa phải */
    div[data-testid="stPopoverBody"] {
        width: 380px !important;
        max-width: 90vw !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "nlp_bot" not in st.session_state or not hasattr(st.session_state["nlp_bot"], "_extract_intent_prefix"):
    st.session_state["nlp_bot"] = NLPAssistantBot(
        preprocessor=preprocessor,
        sentiment_pipeline=default_pipeline,
        toxic_detector=toxic_detector,
        retrieval_engine=retrieval_engine,
    )
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = [
        {
            "role": "assistant",
            "content": (
                "Xin chào! 👋 Tôi là **Trợ lý AI NLP**.\n"
                "Thử gõ: *\"Kiểm tra: Sản phẩm tốt quá\"* hoặc *\"Tìm: giao hàng chậm\"*."
            ),
        }
    ]

with st.popover("💬", help="Mở Trợ lý Chat AI"):
    col_t, col_clr = st.columns([4, 1])
    col_t.markdown("#### 🤖 Trợ lý AI Kiểm duyệt")
    if col_clr.button("🗑️", key="clr_chat", help="Xóa hội thoại"):
        st.session_state["chat_messages"] = st.session_state["chat_messages"][:1]
        st.session_state["nlp_bot"].state = "idle"
        st.rerun()

    chat_box = st.container(height=320)
    with chat_box:
        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"], unsafe_allow_html=True)

    with st.form("floating_chat_form", clear_on_submit=True):
        c_inp, c_send = st.columns([4, 1])
        chat_prompt = c_inp.text_input(
            "Tin nhắn",
            placeholder="Nhập tin nhắn...",
            label_visibility="collapsed",
        )
        submitted = c_send.form_submit_button("Gửi", type="primary", use_container_width=True)

        if submitted and chat_prompt.strip():
            st.session_state["chat_messages"].append(
                {"role": "user", "content": chat_prompt.strip()}
            )
            bot_out = st.session_state["nlp_bot"].reply(chat_prompt.strip())
            full_reply = (
                f"{bot_out['response']}\n\n"
                f"<sub><i>Intent: `{bot_out['intent']}` | Conf: `{bot_out['confidence']:.2f}` | State: `{bot_out['state']}`</i></sub>"
            )
            st.session_state["chat_messages"].append(
                {"role": "assistant", "content": full_reply}
            )
            st.rerun()
