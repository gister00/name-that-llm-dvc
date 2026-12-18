"""Train stage: TF-IDF (word + char n-grams) + linear classifier.

Input : data/processed/train.csv, data/processed/val.csv
Output: models/model.pkl, metrics.json
"""
import json
import os

import joblib
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

TRAIN_PATH = "data/processed/train.csv"
VAL_PATH = "data/processed/val.csv"
MODEL_PATH = "models/model.pkl"
METRICS_PATH = "metrics.json"


def build_model(p):
    vec = dict(max_features=p.get("max_features"),   # null in YAML = no cap
               min_df=p.get("min_df", 1),
               sublinear_tf=True)
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word",
                                 ngram_range=(1, p["word_ngram_max"]), **vec)),
        ("char", TfidfVectorizer(analyzer=p.get("char_analyzer", "char_wb"),
                                 lowercase=False,
                                 ngram_range=(2, p["char_ngram_max"]), **vec)),
    ])
    if p.get("classifier", "logreg") == "svm":
        clf = LinearSVC(C=p["C"], dual=True, max_iter=5000, random_state=p["seed"])
    else:
        clf = LogisticRegression(C=p["C"], max_iter=2000, random_state=p["seed"])
    return Pipeline([("features", features), ("clf", clf)])


def main():
    with open("params.yaml") as f:
        p = yaml.safe_load(f)["train"]

    train = pd.read_csv(TRAIN_PATH)
    val = pd.read_csv(VAL_PATH)

    model = build_model(p)
    model.fit(train["text"], train["model"])
    pred = model.predict(val["text"])

    metrics = {
        "balanced_accuracy": round(balanced_accuracy_score(val["model"], pred), 4),
        "accuracy": round(accuracy_score(val["model"], pred), 4),
        "f1_macro": round(f1_score(val["model"], pred, average="macro"), 4),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
    }

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
