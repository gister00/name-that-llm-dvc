"""Hyperparameter search for the training stage (run manually, not in dvc.yaml).

Grid search with GroupKFold on the TRAIN split only (grouped by prompt_id),
so every fold holds out unseen prompts and data/processed/val.csv stays
untouched for the final evaluation.
Output: reports/tuning.json
"""
import json
import os
import time

import pandas as pd
import yaml
from sklearn.model_selection import GridSearchCV, GroupKFold

from train import TRAIN_PATH, build_model

GRID = {
    "clf__C": [1.0, 10.0, 30.0],
    "features__word__ngram_range": [(1, 1), (1, 2)],
    "features__char__ngram_range": [(2, 4), (2, 5)],
}
OUT_PATH = "reports/tuning.json"


def to_json(params):
    return {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}


def main():
    with open("params.yaml") as f:
        p = yaml.safe_load(f)["train"]
    train = pd.read_csv(TRAIN_PATH)

    search = GridSearchCV(build_model(p), GRID, scoring="balanced_accuracy",
                          cv=GroupKFold(n_splits=3), n_jobs=-1, verbose=1)
    start = time.time()
    search.fit(train["text"], train["model"], groups=train["prompt_id"])
    minutes = round((time.time() - start) / 60, 1)

    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    ranking = [{"rank": int(r.rank_test_score),
                "params": to_json(r.params),
                "cv_balanced_accuracy": round(r.mean_test_score, 4),
                "std": round(r.std_test_score, 4)}
               for r in res.itertuples()]

    report = {"cv": "GroupKFold(3) by prompt_id on train split",
              "scoring": "balanced_accuracy",
              "minutes": minutes,
              "best_params": to_json(search.best_params_),
              "best_cv_score": round(search.best_score_, 4),
              "ranking": ranking}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nfinished in {minutes} min")
    for r in ranking:
        print(f"{r['rank']:>2}  {r['cv_balanced_accuracy']:.4f} ± {r['std']:.4f}  {r['params']}")
    print("\nBEST:", report["best_params"], report["best_cv_score"])


if __name__ == "__main__":
    main()
