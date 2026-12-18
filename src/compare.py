"""Compare simple model variants with prompt-grouped CV (run manually).

Each variant overrides the train: section of params.yaml.
Output: reports/compare.json
"""
import json
import time

import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, cross_val_score

from train import TRAIN_PATH, build_model

VARIANTS = {
    "A logreg (current params)": {},
    "B linear SVM": {"classifier": "svm", "C": 0.5},
    "C logreg, no cap (min_df=2)": {"max_features": None, "min_df": 2},
    "D linear SVM, no cap, char": {"classifier": "svm", "C": 0.5,
                                   "max_features": None, "min_df": 2,
                                   "char_analyzer": "char"},
}


def main():
    with open("params.yaml") as f:
        base = yaml.safe_load(f)["train"]
    train = pd.read_csv(TRAIN_PATH)

    results = {}
    for name, override in VARIANTS.items():
        start = time.time()
        scores = cross_val_score(build_model({**base, **override}),
                                 train["text"], train["model"],
                                 groups=train["prompt_id"], cv=GroupKFold(3),
                                 scoring="balanced_accuracy", n_jobs=2)
        secs = round(time.time() - start)
        results[name] = {"override": override, "seconds": secs,
                         "cv_balanced_accuracy": round(scores.mean(), 4),
                         "std": round(scores.std(), 4)}
        print(f"{name:32s} {scores.mean():.4f} ± {scores.std():.4f}  ({secs}s)")

    with open("reports/compare.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
