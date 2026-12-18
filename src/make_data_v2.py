"""Create dataset v2: normalise typography of data/raw/train.csv in place.

Replaces typographic punctuation (em/en dashes, curly quotes, ellipsis,
Unicode minus) with ASCII equivalents and collapses whitespace.
Accented letters and math symbols are content, so they are kept.
"""
import re
import sys

import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/raw/train.csv"
EM_DASH = "\u2014"
REPLACEMENTS = {
    EM_DASH: " - ",    # em dash
    "\u2013": " - ",   # en dash
    "\u2212": "-",     # minus sign
    "\u2018": "'",     # left single quote
    "\u2019": "'",     # right single quote / apostrophe
    "\u201c": '"',     # left double quote
    "\u201d": '"',     # right double quote
    "\u2026": "...",   # ellipsis
}


def normalise(text):
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


df = pd.read_csv(PATH)
before = df["text"].copy()
df["text"] = df["text"].map(normalise)

has_typo = lambda s: s.map(lambda t: any(ch in t for ch in REPLACEMENTS))
print("rows:", len(df))
print("passages changed:", int((before != df["text"]).sum()))
print("passages with em-dash   before/after:",
      int(before.str.contains(EM_DASH).sum()), "/",
      int(df["text"].str.contains(EM_DASH).sum()))
print("passages with typography before/after:",
      int(has_typo(before).sum()), "/", int(has_typo(df["text"]).sum()))
df.to_csv(PATH, index=False)
