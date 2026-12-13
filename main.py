# -*- coding: utf-8 -*-
"""
main.py - Chương trình chính Đồ án Xử lý Ngôn ngữ Tự nhiên (VKU)
Đề tài: "Phân loại cảm xúc và phát hiện bình luận tiêu cực/toxic trên mạng xã hội tiếng Việt"
============================================================================================

Tích hợp đầy đủ công nghệ từ các bài Lab (Lab 01 -> Lab 12):
  - Lab 01-03 : underthesea (sent_tokenize, word_tokenize, pos_tag, ner) & chuẩn hóa NFC/teencode
  - Lab 04,06 : TF-IDF + Pipeline (tránh Data Leakage) + Dummy/NB/LogReg/LinearSVC/RandomForest
  - Lab 05    : Word2Vec Embeddings & OOV Coverage (gensim)
  - Lab 07    : Controlled Experiments (Macro F1) & Error Analysis (outputs/predictions.csv)
  - Lab 08    : Deep Learning TextCNN & LSTM (tensorflow.keras)
  - Lab 09    : Confidence threshold + Fallback & Interactive CLI
  - Lab 10    : TF-IDF Cosine Similarity Search (CommentRetrievalEngine)
  - Lab 12    : Fine-tuning Transformer NlpHUST/vi-electra-small (transformers + torch)

Các chế độ chạy:
  python main.py --train               # Chạy pipeline chuẩn (Classical ML + Search + Word2Vec)
  python main.py --train-dl            # Huấn luyện thêm TextCNN & LSTM (Lab 08)
  python main.py --train-transformer   # Fine-tune NlpHUST/vi-electra-small (Lab 12)
  python main.py --predict "câu..."    # Dự đoán cảm xúc + toxic cho 1 câu
  python main.py --search "từ khóa"    # Tìm bình luận tương đồng (Lab 10)
  python main.py --interactive         # Chế độ hỏi-đáp tương tác
"""

import os
import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, accuracy_score

from preprocessing import VietnameseTextPreprocessor
from feature_extraction import compare_pipelines, run_controlled_experiments
from toxic_detector import ToxicDetector
from embeddings_and_search import Word2VecEmbedder, CommentRetrievalEngine, GENSIM_AVAILABLE
from deep_learning_models import (
    KerasTextClassifier,
    ViElectraSentimentClassifier,
    TF_AVAILABLE,
    TRANSFORMERS_AVAILABLE,
)


def banner():
    print("=" * 80)
    print("🎓 ĐỒ ÁN XỬ LÝ NGÔN NGỮ TỰ NHIÊN (VIETNAMESE NLP - VKU)")
    print("📌 Đề tài: Phân loại cảm xúc & Phát hiện bình luận tiêu cực/toxic trên MXH")
    print("=" * 80)


class NLPPipelineApp:
    def __init__(
        self,
        data_path: str = None,
        models_dir: str = "models",
        outputs_dir: str = "outputs",
        confidence_threshold: float = 0.45,
    ):
        if data_path is None:
            data_path = (
                "data/dataset_real.csv"
                if os.path.exists("data/dataset_real.csv")
                else "data/sample_data.csv"
            )
        self.data_path = data_path
        self.models_dir = models_dir
        self.outputs_dir = outputs_dir
        self.confidence_threshold = confidence_threshold
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(outputs_dir, exist_ok=True)

        self.preprocessor = VietnameseTextPreprocessor()
        self.toxic_detector = ToxicDetector()
        self.pipeline_path = os.path.join(self.models_dir, "sentiment_pipeline.pkl")
        self.sentiment_pipeline = None

# [HÀM] Nạp dữ liệu (ưu tiên dataset_real.csv nếu có) và chạy tiền xử lý hàng loạt
    def _load_and_preprocess(self) -> pd.DataFrame:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Không tìm thấy dữ liệu tại: {self.data_path}")
        df = pd.read_csv(self.data_path)
        prep_results = self.preprocessor.batch_preprocess(df["text"].tolist(), build_vocab=True)
        df["tokens"] = [r["tokens_stemmed"] for r in prep_results]
        df["final_text"] = [r["final_text"] for r in prep_results]
        return df

    # [HÀM] Chạy toàn bộ pipeline 8 bước: EDA -> Tiền xử lý -> CV -> Controlled Exp -> Lưu Pipeline -> W2V -> Search -> Toxic
    def run_full_pipeline(self):
        banner()
        print("\n🚀 BƯỚC 1: NẠP & KHÁM PHÁ DỮ LIỆU (EDA)")
        print("-" * 60)
        df = self._load_and_preprocess()
        print(f"-> Tổng số mẫu: {len(df)}")
        for label, count in df["sentiment"].value_counts().items():
            print(f"   • {label:10s}: {count:3d} ({count / len(df) * 100:.1f}%)")
        print(f"-> Số bình luận toxic: {df['toxic'].sum()} ({df['toxic'].mean() * 100:.1f}%)")

        print("\n🧹 BƯỚC 2: TIỀN XỬ LÝ & PHÂN TÍCH NGÔN NGỮ (LAB 01 & LAB 03)")
        print("-" * 60)
        sample_raw = df["text"].iloc[0]
        ling = self.preprocessor.analyze_linguistic_features(sample_raw)
        print(f"  [Gốc]      : {sample_raw}")
        print(f"  [Sau XL]   : {df['final_text'].iloc[0]}")
        print(f"  [POS Tags] : {ling['pos_tags'][:6]} ...")

        print("\n⚙️ BƯỚC 3 & 4: SO SÁNH MÔ HÌNH KHÔNG RÒ RỈ DỮ LIỆU (LAB 06 - PIPELINE)")
        print("-" * 60)
        cmp_df = compare_pipelines(
            df["final_text"], df["sentiment"], cv=5, ngram_range=(1, 2), verbose=True
        )
        print("\nBảng xếp hạng Cross-Validation (theo Macro F1):")
        print(cmp_df.to_string(index=False))

        print("\n🔬 BƯỚC 5: THỰC NGHIỆM CÓ KIỂM SOÁT & ERROR ANALYSIS (LAB 07)")
        print("-" * 60)
        X_train, X_test, y_train, y_test = train_test_split(
            df["final_text"], df["sentiment"], test_size=0.2, stratify=df["sentiment"], random_state=42
        )
        pred_csv = os.path.join(self.outputs_dir, "predictions.csv")
        exp_df = run_controlled_experiments(
            X_train, y_train, X_test, y_test, save_predictions_path=pred_csv
        )
        print(exp_df.to_string(index=False))
        print(f"-> Đã lưu bảng dự đoán & lỗi tại: {pred_csv}")

        # Huấn luyện Pipeline chính (char_wb + word TF-IDF -> Logistic Regression) để lưu dùng lại
        self.sentiment_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        self.sentiment_pipeline.fit(X_train, y_train)
        test_preds = self.sentiment_pipeline.predict(X_test)
        print(f"\n-> Test Accuracy: {accuracy_score(y_test, test_preds):.4f} | Test Macro F1: {f1_score(y_test, test_preds, average='macro'):.4f}")
        print(classification_report(y_test, test_preds, zero_division=0))
        joblib.dump(self.sentiment_pipeline, self.pipeline_path)
        print(f"-> Đã lưu Pipeline tại: {self.pipeline_path}")

        print("\n🧠 BƯỚC 6: WORD2VEC EMBEDDINGS & COVERAGE (LAB 05)")
        print("-" * 60)
        if GENSIM_AVAILABLE:
            w2v = Word2VecEmbedder(vector_size=64, window=4, min_count=1, epochs=30)
            w2v.fit(df["tokens"].tolist())
            cov = w2v.document_coverage(df["tokens"].iloc[0])
            print(f"-> Word2Vec Vocab: {len(w2v.model.wv)} từ | Coverage mẫu đầu: {cov['coverage']:.1%}")
        else:
            print("[!] Bỏ qua Word2Vec (chưa cài gensim).")

        print("\n🔍 BƯỚC 7: TÌM KIẾM BÌNH LUẬN TƯƠNG ĐỒNG (LAB 10 - COSINE SIMILARITY)")
        print("-" * 60)
        engine = CommentRetrievalEngine(ngram_range=(1, 2)).build_index(df, text_fields=("text",))
        hits = engine.search("giao hàng chậm, chất lượng kém", top_k=3)
        print("Truy vấn: 'giao hàng chậm, chất lượng kém' -> Top 3 tương đồng:")
        print(hits[["score", "sentiment", "toxic", "text"]].to_string(index=False))

        print("\n🛡️ BƯỚC 8: PHÁT HIỆN BÌNH LUẬN TOXIC (RULE-BASED + EXPLAINABILITY)")
        print("-" * 60)
        for c in [
            "Khóa học này dạy hay lắm, em cảm ơn thầy cô nhiều ạ!",
            "Mày ngu vừa thôi con ch*, phát biểu linh tinh vừa phải",
        ]:
            det = self.toxic_detector.rule_based_detect(c)
            print(f"Văn bản: \"{c}\"")
            print(f"  => Toxic: {'CÓ (NGUY HIỂM)' if det['is_toxic'] else 'KHÔNG'} | Điểm: {det.get('score', 0.0):.2f}")
            if det.get("matched_kw"):
                print(f"  => Từ khóa vi phạm: {det['matched_kw']}")

        print("\n" + "=" * 80)
        print("✅ TOÀN BỘ PIPELINE NLP (THEO LAB 01-10) ĐÃ HOÀN TẤT!")
        print("=" * 80)

    # [HÀM] Huấn luyện & đánh giá mô hình Deep Learning TextCNN và LSTM
    def train_deep_learning(self):
        banner()
        if not TF_AVAILABLE:
            print("[!] Cần cài đặt TensorFlow để chạy Lab 08: pip install tensorflow")
            return
        df = self._load_and_preprocess()
        X_train, X_test, y_train, y_test = train_test_split(
            df["final_text"].tolist(), df["sentiment"].tolist(),
            test_size=0.2, stratify=df["sentiment"], random_state=42
        )
        for arch in ("cnn", "lstm"):
            print(f"\n🔥 Huấn luyện mô hình Keras {arch.upper()} (Lab 08)...")
            clf = KerasTextClassifier(arch=arch, max_words=3000, max_len=48, embedding_dim=64)
            clf.fit(X_train, y_train, epochs=12, batch_size=8, verbose=0)
            res = clf.evaluate(X_test, y_test)
            print(f"  => {res['model']} | Accuracy={res['accuracy']:.4f} | Macro F1={res['macro_f1']:.4f}")

    # [HÀM] Fine-tune mô hình Transformer tiếng Việt NlpHUST/vi-electra-small
    def train_transformer(self):
        banner()
        if not TRANSFORMERS_AVAILABLE:
            print("[!] Cần cài đặt torch, transformers, datasets, accelerate để chạy Lab 12.")
            return
        df = self._load_and_preprocess()
        X_train, X_val, y_train, y_val = train_test_split(
            df["text"].tolist(), df["sentiment"].tolist(),
            test_size=0.2, stratify=df["sentiment"], random_state=42
        )
        print(f"\n🤖 Fine-tuning {ViElectraSentimentClassifier.DEFAULT_MODEL_NAME} (Lab 12)...")
        clf = ViElectraSentimentClassifier(max_length=64)
        out_dir = os.path.join(self.models_dir, "vielectra_sentiment")
        info = clf.fit(X_train, y_train, X_val, y_val, output_dir=out_dir, epochs=2, batch_size=4)
        print(f"-> Hoàn tất! Train Loss={info['train_loss']} | Val Metrics={info['val_metrics']}")
        print(f"-> Đã lưu model tại: {info['saved_dir']}")

    # [HÀM] Tìm kiếm top-k bình luận tương đồng theo Cosine Similarity
    def search_similar(self, query: str, top_k: int = 5):
        df = pd.read_csv(self.data_path)
        engine = CommentRetrievalEngine(ngram_range=(1, 2)).build_index(df, text_fields=("text",))
        res = engine.search(query, top_k=top_k)
        print(f"\n🔍 Kết quả tìm kiếm tương đồng cho: \"{query}\"")
        print(res.to_string(index=False))

    # [HÀM] Dự đoán cảm xúc (có kiểm tra ngưỡng Fallback) & kiểm tra Toxic cho 1 câu
    def predict_one(self, text: str):
        prep_res = self.preprocessor.preprocess(text)
        cleaned = prep_res["final_text"]

        if self.sentiment_pipeline is None:
            if os.path.exists(self.pipeline_path):
                self.sentiment_pipeline = joblib.load(self.pipeline_path)
            else:
                df = self._load_and_preprocess()
                self.sentiment_pipeline = Pipeline([
                    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=5000, sublinear_tf=True)),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ])
                self.sentiment_pipeline.fit(df["final_text"], df["sentiment"])

        probs = self.sentiment_pipeline.predict_proba([cleaned])[0]
        classes = self.sentiment_pipeline.classes_
        best_idx = int(probs.argmax())
        sent_pred = classes[best_idx]
        confidence = float(probs[best_idx])

        # Fallback policy theo Lab 09
        is_uncertain = confidence < self.confidence_threshold
        toxic_res = self.toxic_detector.rule_based_detect(text)

        print("\n" + "=" * 62)
        print(f"📝 KẾT QUẢ PHÂN TÍCH: \"{text}\"")
        print("=" * 62)
        print(f"🔹 Tokens        : {prep_res['tokens']}")
        if is_uncertain:
            print(f"🔹 Cảm xúc       : KHÔNG CHẮC CHẮN / FALLBACK (gần nhất: {sent_pred.upper()}, {confidence:.1%})")
        else:
            print(f"🔹 Cảm xúc       : {sent_pred.upper()} (Độ tin cậy: {confidence:.1%})")
        print(f"🔹 Độc hại (Toxic): {'CÓ (Nguy cơ vi phạm)' if toxic_res['is_toxic'] else 'KHÔNG'}")
        print(f"🔹 Điểm Toxicity : {toxic_res.get('score', 0.0):.2f} / 1.00")
        if toxic_res.get("matched_kw"):
            print(f"⚠️ Từ khóa vi phạm: {toxic_res['matched_kw']}")
        print("=" * 62 + "\n")

    # [HÀM] Vòng lặp nhập câu hỏi trực tiếp từ bàn phím trên Terminal
    def interactive_mode(self):
        banner()
        print("\n💬 CHẾ ĐỘ NHẬP LIỆU TƯƠNG TÁC (Gõ 'exit' hoặc 'quit' để thoát)")
        print("-" * 60)
        while True:
            try:
                user_input = input("\n👉 Nhập bình luận cần kiểm tra: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit", "thoat"]:
                    print("Tạm biệt!")
                    break
                self.predict_one(user_input)
            except KeyboardInterrupt:
                print("\nĐã dừng chương trình.")
                break


# [HÀM CHÍNH] Đọc tham số dòng lệnh (--train, --predict, --search, ...) và gọi chức năng tương ứng
def main():
    parser = argparse.ArgumentParser(description="Vietnamese Sentiment & Toxic Detection NLP (VKU)")
    parser.add_argument("--train", action="store_true", help="Chạy pipeline chuẩn (Lab 01-10)")
    parser.add_argument("--train-dl", action="store_true", help="Huấn luyện TextCNN & LSTM (Lab 08)")
    parser.add_argument("--train-transformer", action="store_true", help="Fine-tune NlpHUST/vi-electra-small (Lab 12)")
    parser.add_argument("--search", "-s", type=str, help="Tìm bình luận tương đồng theo Cosine Similarity (Lab 10)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Chạy chế độ gõ thử nghiệm tương tác")
    parser.add_argument("--predict", "-p", type=str, help="Dự đoán cảm xúc & toxic cho một câu bình luận")
    args = parser.parse_args()

    app = NLPPipelineApp()

    if args.predict:
        app.predict_one(args.predict)
    elif args.search:
        app.search_similar(args.search)
    elif args.train_dl:
        app.train_deep_learning()
    elif args.train_transformer:
        app.train_transformer()
    elif args.interactive:
        app.interactive_mode()
    else:
        app.run_full_pipeline()


if __name__ == "__main__":
    main()
