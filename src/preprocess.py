"""Preprocess stage: clean texts and split train/validation by prompt.

Input : data/raw/train.csv
Output: data/processed/train.csv, data/processed/val.csv
"""
import os

import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

RAW_PATH = "data/raw/train.csv"
OUT_DIR = "data/processed"


def main():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["preprocess"]

    df = pd.read_csv(RAW_PATH)
    df = df.dropna(subset=["text", "model"]).drop_duplicates(subset="text")
    df["text"] = df["text"].str.strip()
    if params["lowercase"]:
        df["text"] = df["text"].str.lower()

    # Hold out whole prompts, like the hidden Kaggle test set does.
    splitter = GroupShuffleSplit(n_splits=1, test_size=params["test_size"],
                                 random_state=params["seed"])
    train_idx, val_idx = next(splitter.split(df, groups=df["prompt_id"]))
    train, val = df.iloc[train_idx], df.iloc[val_idx]

    os.makedirs(OUT_DIR, exist_ok=True)
    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    val.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    print(f"train: {len(train)} rows / {train['prompt_id'].nunique()} prompts")
    print(f"val  : {len(val)} rows / {val['prompt_id'].nunique()} prompts")
    print("prompt overlap:", len(set(train["prompt_id"]) & set(val["prompt_id"])))


if __name__ == "__main__":
    main()
