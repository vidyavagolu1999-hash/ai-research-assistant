"""
Trains a TensorFlow text-classification model that predicts a document's
category (requirement 4.7).

Pipeline stages (each explicitly called out per the assignment's stage table):
  1. Data preprocessing   -> load CSV, clean text, train/val/test split
  2. Feature engineering  -> Keras Tokenizer (bag-of-words vocab) + padded
                              integer sequences (bag-of-embeddings approach)
  3. Model training        -> Embedding -> GlobalAveragePooling1D -> Dense
                              (a lightweight, fast-to-train architecture
                              appropriate for short document excerpts;
                              swap in an LSTM/Transformer for longer docs)
  4. Model evaluation      -> accuracy + classification report on a held-out
                              test split
  5. Model persistence     -> saves classifier.keras, tokenizer.pkl,
                              label_encoder.pkl to ml/saved_model/
  6. Prediction API        -> implemented in app/services/classification_service.py,
                              which loads these exact artifacts

Usage:
    python ml/train_classifier.py --data ml/sample_dataset/documents.csv

For a real submission, replace/extend ml/sample_dataset/documents.csv with a
larger labelled dataset (e.g. arXiv abstracts by category, or your own
scraped/labelled corpus) — the pipeline itself does not change.
"""
import argparse
import os
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

MAX_SEQUENCE_LENGTH = 200
MAX_VOCAB_SIZE = 20000
EMBEDDING_DIM = 64


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main(data_path: str, output_dir: str, epochs: int, batch_size: int):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras import layers, models, callbacks

    os.makedirs(output_dir, exist_ok=True)

    # ---------- 1. Data preprocessing ----------
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "category"])
    df["text"] = df["text"].astype(str).apply(clean_text)
    print(f"Loaded {len(df)} labelled examples across {df['category'].nunique()} categories")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["category"])
    num_classes = len(label_encoder.classes_)

    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        df["text"].tolist(), y, test_size=0.3, random_state=42, stratify=y
    )
    X_val_text, X_test_text, y_val, y_test = train_test_split(
        X_temp_text, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    print(f"Split -> train={len(X_train_text)} val={len(X_val_text)} test={len(X_test_text)}")

    # ---------- 2. Feature engineering ----------
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train_text)

    def to_padded(texts):
        seqs = tokenizer.texts_to_sequences(texts)
        return pad_sequences(seqs, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")

    X_train = to_padded(X_train_text)
    X_val = to_padded(X_val_text)
    X_test = to_padded(X_test_text)

    vocab_size = min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)

    # ---------- 3. Model training ----------
    model = models.Sequential([
        layers.Input(shape=(MAX_SEQUENCE_LENGTH,)),
        layers.Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=2,
    )

    # ---------- 4. Model evaluation ----------
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

    # ---------- 5. Model persistence ----------
    model.save(os.path.join(output_dir, "classifier.keras"))
    with open(os.path.join(output_dir, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)
    with open(os.path.join(output_dir, "label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)
    print(f"Saved model + tokenizer + label encoder to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="ml/sample_dataset/documents.csv")
    parser.add_argument("--output", default="ml/saved_model")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    main(args.data, args.output, args.epochs, args.batch_size)
