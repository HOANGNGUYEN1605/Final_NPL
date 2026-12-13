# -*- coding: utf-8 -*-
"""
deep_learning_models.py
=======================
Module học sâu & Transformer cho phân loại cảm xúc / toxic tiếng Việt,
tích hợp công nghệ từ Lab 08 và Lab 12:
  1. Lab 08 — Deep Learning với TensorFlow/Keras:
     - Tokenizer + pad_sequences + Embedding Layer
     - TextCNN (Conv1D + GlobalMaxPooling1D)
     - LSTM (Long Short-Term Memory)
  2. Lab 12 — Transformer Fine-tuning (CPU-First):
     - Pretrained Vietnamese Encoder: NlpHUST/vi-electra-small
     - AutoTokenizer + AutoModelForSequenceClassification + Hugging Face Trainer
     - Save / Reload / Inference với torch.no_grad() + softmax
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder

# TensorFlow / Keras (Lab 08)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# PyTorch + Transformers + Datasets (Lab 12)
try:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        TrainingArguments,
        Trainer,
        set_seed,
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


# ==============================================================================
# PHẦN 1: DEEP LEARNING — TEXTCNN & LSTM (LAB 08)
# ==============================================================================

# [HÀM] Tạo kiến trúc mạng TextCNN (Embedding -> Conv1D -> GlobalMaxPooling -> Softmax)
def build_cnn_model(
    vocab_size: int,
    max_len: int = 64,
    num_classes: int = 3,
    embedding_dim: int = 64,
    filters: int = 64,
    kernel_size: int = 3,
):
    """Xây dựng mô hình TextCNN (Conv1D + GlobalMaxPooling1D) theo Lab 08."""
    if not TF_AVAILABLE:
        raise ImportError("Cần cài đặt tensorflow: pip install tensorflow")

    model = keras.Sequential([
        layers.Input(shape=(max_len,)),
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
        layers.Conv1D(filters=filters, kernel_size=kernel_size, activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# [HÀM] Tạo kiến trúc mạng LSTM xử lý chuỗi tuần tự (Embedding -> LSTM -> Dropout -> Softmax)
def build_lstm_model(
    vocab_size: int,
    max_len: int = 64,
    num_classes: int = 3,
    embedding_dim: int = 64,
    lstm_units: int = 64,
):
    """Xây dựng mô hình LSTM cho phân loại văn bản theo Lab 08."""
    if not TF_AVAILABLE:
        raise ImportError("Cần cài đặt tensorflow: pip install tensorflow")

    model = keras.Sequential([
        layers.Input(shape=(max_len,)),
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True),
        layers.LSTM(units=lstm_units),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class KerasTextClassifier:
    """
    Wrapper huấn luyện và đánh giá TextCNN / LSTM theo quy trình Lab 08:
    Tokenizer (fit trên TRAIN) -> pad_sequences -> Train -> Evaluate (Macro F1).
    """

    def __init__(
        self,
        arch: str = "cnn",
        max_words: int = 5000,
        max_len: int = 64,
        embedding_dim: int = 64,
    ):
        if not TF_AVAILABLE:
            raise ImportError("Thư viện 'tensorflow' chưa được cài đặt.")
        if arch not in ("cnn", "lstm"):
            raise ValueError("arch phải là 'cnn' hoặc 'lstm'")
        self.arch = arch
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.label_encoder = LabelEncoder()
        self.model = None
        self.history = None

    # [HÀM] Fit Tokenizer CHỈ trên tập TRAIN (tránh Data Leakage), pad chuỗi và huấn luyện TextCNN/LSTM
    def fit(
        self,
        X_train_texts: List[str],
        y_train: List[str],
        epochs: int = 10,
        batch_size: int = 16,
        validation_split: float = 0.15,
        verbose: int = 1,
    ) -> "KerasTextClassifier":
        y_enc = self.label_encoder.fit_transform(y_train)
        num_classes = len(self.label_encoder.classes_)

        # Chỉ fit Tokenizer trên TRAIN để tránh Data Leakage
        self.tokenizer.fit_on_texts(X_train_texts)
        seqs = self.tokenizer.texts_to_sequences(X_train_texts)
        X_pad = pad_sequences(seqs, maxlen=self.max_len, padding="post", truncating="post")

        vocab_size = min(self.max_words, len(self.tokenizer.word_index) + 1)
        if self.arch == "cnn":
            self.model = build_cnn_model(
                vocab_size=vocab_size,
                max_len=self.max_len,
                num_classes=num_classes,
                embedding_dim=self.embedding_dim,
            )
        else:
            self.model = build_lstm_model(
                vocab_size=vocab_size,
                max_len=self.max_len,
                num_classes=num_classes,
                embedding_dim=self.embedding_dim,
            )

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
        self.history = self.model.fit(
            X_pad,
            y_enc,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=verbose,
        )
        return self

    # [HÀM] Chuyển câu mới thành chuỗi ID, chạy qua mô hình Keras và trả về nhãn + xác suất
    def predict(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model chưa được huấn luyện.")
        seqs = self.tokenizer.texts_to_sequences(texts)
        X_pad = pad_sequences(seqs, maxlen=self.max_len, padding="post", truncating="post")
        probs = self.model.predict(X_pad, verbose=0)
        pred_ids = np.argmax(probs, axis=-1)
        labels = self.label_encoder.inverse_transform(pred_ids)
        return labels, probs

    # [HÀM] Đánh giá mô hình Deep Learning bằng Accuracy & Macro F1
    def evaluate(self, X_test_texts: List[str], y_test: List[str]) -> Dict[str, Any]:
        preds, _ = self.predict(X_test_texts)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        return {
            "model": f"Keras-{self.arch.upper()}",
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "report": classification_report(y_test, preds, zero_division=0),
        }


# ==============================================================================
# PHẦN 2: TRANSFORMER FINE-TUNING — viELECTRA (LAB 12)
# ==============================================================================

class ViElectraSentimentClassifier:
    """
    Fine-tuning mô hình Transformer tiếng Việt (NlpHUST/vi-electra-small) theo Lab 12.
    Hỗ trợ chạy CPU-first (CPU_FAST / GPU_FULL), lưu và nạp lại model qua save_pretrained().
    """

    DEFAULT_MODEL_NAME = "NlpHUST/vi-electra-small"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        max_length: int = 64,
        seed: int = 42,
    ):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Cần cài đặt torch, transformers, datasets, accelerate: "
                "pip install torch transformers datasets accelerate"
            )
        set_seed(seed)
        self.model_name = model_name
        self.max_length = max_length
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = None
        self.label2id: Dict[str, int] = {}
        self.id2label: Dict[int, str] = {}

    def _prepare_dataset(self, texts: List[str], labels: List[int]) -> "Dataset":
        df = pd.DataFrame({"input_text": list(texts), "labels": list(labels)})
        ds = Dataset.from_pandas(df, preserve_index=False)
        return ds.map(
            lambda x: self.tokenizer(
                x["input_text"], truncation=True, max_length=self.max_length
            ),
            batched=True,
            remove_columns=["input_text"],
        )

    # [HÀM] Tính Accuracy và Macro F1 trong lúc Hugging Face Trainer đánh giá từng epoch
    @staticmethod
    def compute_metrics(eval_pred) -> Dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }

    # [HÀM] Fine-tune mô hình Transformer tiếng Việt (NlpHUST/vi-electra-small) và lưu checkpoint
    def fit(
        self,
        train_texts: List[str],
        train_labels: List[str],
        val_texts: List[str],
        val_labels: List[str],
        output_dir: str = "models/vielectra_sentiment",
        epochs: int = 2,
        batch_size: int = 4,
        learning_rate: float = 2e-5,
    ) -> Dict[str, Any]:
        unique_labels = sorted(list(set(train_labels)))
        self.label2id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.id2label = {idx: lbl for lbl, idx in self.label2id.items()}

        y_train_ids = [self.label2id[l] for l in train_labels]
        y_val_ids = [self.label2id[l] for l in val_labels]

        train_ds = self._prepare_dataset(train_texts, y_train_ids)
        val_ds = self._prepare_dataset(val_texts, y_val_ids)
        collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(unique_labels),
            id2label=self.id2label,
            label2id=self.label2id,
        )

        use_cpu = not torch.cuda.is_available()
        args = TrainingArguments(
            output_dir=str(Path(output_dir) / "_runs"),
            eval_strategy="epoch",
            save_strategy="no",
            learning_rate=learning_rate,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=8,
            logging_strategy="epoch",
            weight_decay=0.01,
            report_to="none",
            seed=self.seed,
            use_cpu=use_cpu,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            fp16=False,
            bf16=False,
        )

        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=self.compute_metrics,
            processing_class=self.tokenizer,
        )

        train_result = trainer.train()
        eval_metrics = trainer.evaluate()

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        return {
            "train_loss": round(float(train_result.training_loss), 4),
            "val_metrics": eval_metrics,
            "saved_dir": output_dir,
        }

    # [HÀM] Nạp lại mô hình Transformer đã fine-tune từ thư mục đã lưu
    @classmethod
    def load(cls, model_dir: str, max_length: int = 64) -> "ViElectraSentimentClassifier":
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Cần cài đặt torch và transformers.")
        instance = cls.__new__(cls)
        instance.model_name = model_dir
        instance.max_length = max_length
        instance.seed = 42
        instance.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        instance.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        instance.model.eval()
        instance.id2label = {
            int(k): v for k, v in instance.model.config.id2label.items()
        }
        instance.label2id = {v: k for k, v in instance.id2label.items()}
        return instance

    # [HÀM] Dự đoán cảm xúc 1 câu bằng Transformer (tắt gradient bằng torch.no_grad)
    def predict(self, text: str) -> Tuple[str, float]:
        if self.model is None:
            raise RuntimeError("Model chưa được train hoặc load.")
        self.model.eval()
        inp = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_length
        )
        with torch.no_grad():
            logits = self.model(**inp).logits
            probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        idx = int(np.argmax(probs))
        return self.id2label[idx], round(float(probs[idx]), 4)
