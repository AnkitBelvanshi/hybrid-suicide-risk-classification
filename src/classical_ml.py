"""
TF-IDF feature extraction + four classical classifiers.

WHY FOUR MODELS?
  - Logistic Regression: strong linear baseline, probabilistic, fast.
  - Linear SVM: robust to high-dim sparse features; often beats LR by 1-2 pts.
  - Random Forest: non-linear, captures feature interactions, but TF-IDF is
    already high-dim sparse so RF is usually worst here — we include it as a
    sanity check / diversity for the ensemble story.
  - XGBoost: gradient boosting; in practice the strongest non-neural model
    on text with TF-IDF + a good number of estimators.

We pick the WINNER on validation F1 and freeze it as the classical branch
of the ensemble.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from . import config
from .evaluation import report


# --------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------- #
def build_tfidf(train_texts: list[str]) -> TfidfVectorizer:
    vec = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        max_df=config.TFIDF_MAX_DF,
        sublinear_tf=True,      # log-scale term freq — helps with long posts
        strip_accents="unicode",
    )
    vec.fit(train_texts)
    return vec


# --------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------- #
def get_models() -> dict:
    """Returns uninstantiated (name -> estimator) dict."""
    return {
        "logreg": LogisticRegression(
            C=1.0, max_iter=1000, n_jobs=-1, random_state=config.SEED
        ),
        # LinearSVC has no predict_proba; wrap in CalibratedClassifierCV
        # so we can get probabilities for the soft-vote ensemble.
        "svm": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=config.SEED, dual="auto"),
            cv=3,
        ),
        "rf": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            n_jobs=-1,
            random_state=config.SEED,
        ),
        "xgb": XGBClassifier(**config.XGB_PARAMS),
    }


# --------------------------------------------------------------------- #
# Train + evaluate
# --------------------------------------------------------------------- #
def train_all(splits: dict[str, pd.DataFrame]) -> dict:
    train_df, val_df = splits["train"], splits["val"]

    print("→ Fitting TF-IDF vectorizer on training set...")
    vec = build_tfidf(train_df["text_clean"].tolist())
    X_train = vec.transform(train_df["text_clean"])
    X_val = vec.transform(val_df["text_clean"])
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    results = {}
    models = {}
    for name, model in get_models().items():
        print(f"\n→ Training {name.upper()}...")
        model.fit(X_train, y_train)
        proba_val = model.predict_proba(X_val)[:, 1]
        pred_val = (proba_val >= 0.5).astype(int)
        metrics = report(y_val, pred_val, proba_val, title=f"{name} — validation")
        results[name] = metrics
        models[name] = model

    # Pick best by positive-class F1 (what we care about for at-risk detection)
    best = max(results, key=lambda k: results[k]["f1_pos"])
    print(f"\n🏆 Best classical model on val (F1_pos): {best}  "
          f"({results[best]['f1_pos']:.4f})")

    return {"vectorizer": vec, "models": models, "results": results, "best": best}


def save_classical(artifact: dict, out_dir: Path = config.MODELS_DIR / "classical"):
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact["vectorizer"], out_dir / "tfidf.joblib")
    for name, model in artifact["models"].items():
        joblib.dump(model, out_dir / f"{name}.joblib")
    joblib.dump({"best": artifact["best"], "results": artifact["results"]},
                out_dir / "meta.joblib")
    print(f"Saved classical artifacts to {out_dir}")


def load_classical(in_dir: Path = config.MODELS_DIR / "classical") -> dict:
    meta = joblib.load(in_dir / "meta.joblib")
    vec = joblib.load(in_dir / "tfidf.joblib")
    models = {}
    for name in ("logreg", "svm", "rf", "xgb"):
        p = in_dir / f"{name}.joblib"
        if p.exists():
            models[name] = joblib.load(p)
    return {"vectorizer": vec, "models": models, **meta}
