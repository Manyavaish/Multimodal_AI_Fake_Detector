from __future__ import annotations

import json
from pathlib import Path

from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "ml_dataset.json"
MODEL_PATH = BASE_DIR / "ml_model.joblib"


def load_samples() -> tuple[list[str], list[int]]:
    records = json.loads(DATASET_PATH.read_text())
    texts = [record["text"] for record in records]
    labels = [1 if record["label"] == "ai" else 0 for record in records]
    return texts, labels


def train() -> None:
    texts, labels = load_samples()

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )

    pipeline.fit(texts, labels)
    dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
