"""
Text cleaning + train/val/test splitting.
"""
import re
import string
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

# --------------------------------------------------------------------- #
# 1. Cleaning
# --------------------------------------------------------------------- #
URL_RE = re.compile(r"http\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
MULTISPACE_RE = re.compile(r"\s+")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")


def light_clean(text: str) -> str:
    """Minimal cleaning suitable for LLM input — preserves semantics."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def heavy_clean(text: str) -> str:
    """
    Aggressive cleaning for TF-IDF path.
    NOTE: We intentionally KEEP stopwords like 'not', 'no', 'never' because
    they flip sentiment. NLTK's default stopword list removes them — that's
    a classic beginner mistake for sentiment/risk tasks.
    """
    text = light_clean(text).lower()
    text = NON_ASCII_RE.sub(" ", text)
    # Keep apostrophes so "don't" survives; remove other punctuation
    text = text.translate(str.maketrans("", "", string.punctuation.replace("'", "")))
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


# --------------------------------------------------------------------- #
# 2. Load + split
# --------------------------------------------------------------------- #
def load_and_split(
    csv_path: Path = config.RAW_CSV,
    max_samples: int | None = config.MAX_SAMPLES,
    seed: int = config.SEED,
) -> dict[str, pd.DataFrame]:
    """
    Loads the Kaggle 'Suicide_Detection.csv' and produces a stratified
    train/val/test split.

    Expected columns: ['Unnamed: 0', 'text', 'class']
    class values: 'suicide' | 'non-suicide'
    """
    df = pd.read_csv(csv_path)
    df = df.rename(columns={c: c.strip() for c in df.columns})
    df = df[["text", "class"]].dropna()
    df["label"] = df["class"].map(config.LABEL2ID)

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    # Two-stage stratified split
    train_df, tmp_df = train_test_split(
        df,
        test_size=(config.TEST_SIZE + config.VAL_SIZE),
        stratify=df["label"],
        random_state=seed,
    )
    rel_test = config.TEST_SIZE / (config.TEST_SIZE + config.VAL_SIZE)
    val_df, test_df = train_test_split(
        tmp_df, test_size=rel_test, stratify=tmp_df["label"], random_state=seed
    )

    # Attach both text variants
    for part in (train_df, val_df, test_df):
        part["text_raw"] = part["text"].map(light_clean)
        part["text_clean"] = part["text"].map(heavy_clean)

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print(f"Label balance (train): {train_df['label'].value_counts(normalize=True).to_dict()}")
    return {"train": train_df, "val": val_df, "test": test_df}


def save_splits(splits: dict[str, pd.DataFrame], out_dir: Path = config.PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    print(f"Saved splits to {out_dir}")


def load_splits(in_dir: Path = config.PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(in_dir / f"{name}.parquet") for name in ("train", "val", "test")}
