"""
Inference-side wrapper around the TensorFlow document classifier
(requirement 4.7). Training lives separately in ml/train_classifier.py —
this module only loads the already-trained artifacts (Keras model +
tokenizer + label encoder) and exposes a predict() function used both by
the auto-classification-on-upload step and the standalone /classify API.

Artifacts are loaded lazily and cached so the (relatively expensive)
TensorFlow model load happens once per process.
"""
import json
import os
import pickle
from functools import lru_cache
from typing import Dict

from app.core.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

MAX_SEQUENCE_LENGTH = 200


class ClassificationService:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self._load_attempted = False

    def _lazy_load(self):
        if self._load_attempted:
            return
        self._load_attempted = True
        model_dir = settings.CLASSIFIER_MODEL_DIR
        model_path = os.path.join(model_dir, "classifier.keras")
        tokenizer_path = os.path.join(model_dir, "tokenizer.pkl")
        labels_path = os.path.join(model_dir, "label_encoder.pkl")

        if not (os.path.exists(model_path) and os.path.exists(tokenizer_path) and os.path.exists(labels_path)):
            logger.warning(
                "Classifier artifacts not found in {}. Run `python ml/train_classifier.py` first. "
                "Classification will be unavailable until then.", model_dir
            )
            return

        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        with open(tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        with open(labels_path, "rb") as f:
            self.label_encoder = pickle.load(f)
        logger.info("Loaded TensorFlow classifier from {}", model_dir)

    def is_ready(self) -> bool:
        self._lazy_load()
        return self.model is not None

    def predict(self, text: str) -> Dict:
        self._lazy_load()
        if self.model is None:
            raise RuntimeError(
                "Classifier model not trained/loaded. Run `python ml/train_classifier.py` first."
            )
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding="post", truncating="post")
        probs = self.model.predict(padded, verbose=0)[0]
        top_idx = int(probs.argmax())
        category = self.label_encoder.inverse_transform([top_idx])[0]
        confidence = float(probs[top_idx])
        return {
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "below_threshold": confidence < settings.CLASSIFIER_CONFIDENCE_THRESHOLD,
        }


@lru_cache
def get_classification_service() -> ClassificationService:
    return ClassificationService()
