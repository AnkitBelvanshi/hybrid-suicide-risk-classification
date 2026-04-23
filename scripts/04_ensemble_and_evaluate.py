"""
Final stage:
  1. Predict val + test probabilities from BEST classical model.
  2. Predict val + test probabilities from fine-tuned LLM.
  3. Tune (w, threshold) on VAL.
  4. Report FINAL metrics on TEST.
"""
import json
from pathlib import Path

import numpy as np

from src import config
from src.classical_ml import load_classical
from src.ensemble import evaluate_ensemble, tune_ensemble
from src.evaluation import report
from src.llm_finetuning import predict_proba as llm_predict_proba
from src.preprocessing import load_splits


def main():
    splits = load_splits()
    val_df, test_df = splits["val"], splits["test"]

    # -------- 1. Classical branch --------
    cls = load_classical()
    vec = cls["vectorizer"]
    best_name = cls["best"]
    best_model = cls["models"][best_name]
    print(f"Using classical model: {best_name}")

    X_val = vec.transform(val_df["text_clean"])
    X_test = vec.transform(test_df["text_clean"])
    p_cls_val = best_model.predict_proba(X_val)[:, 1]
    p_cls_test = best_model.predict_proba(X_test)[:, 1]

    # -------- 2. LLM branch --------
    llm_dir = config.MODELS_DIR / "llm" / "best"
    p_llm_val = llm_predict_proba(val_df["text_raw"].tolist(), llm_dir)
    p_llm_test = llm_predict_proba(test_df["text_raw"].tolist(), llm_dir)

    # -------- 3. Standalone baselines (for comparison) --------
    y_val = val_df["label"].values
    y_test = test_df["label"].values
    print("\n===== STANDALONE BASELINES =====")
    report(y_test, (p_cls_test >= 0.5).astype(int), p_cls_test,
           title=f"{best_name} only — test")
    report(y_test, (p_llm_test >= 0.5).astype(int), p_llm_test,
           title="LLM only — test")

    # -------- 4. Tune on val, evaluate on test --------
    cfg, grid_df = tune_ensemble(y_val, p_cls_val, p_llm_val)
    grid_df.to_csv(config.RESULTS_DIR / "ensemble_grid.csv", index=False)

    final = evaluate_ensemble(y_test, p_cls_test, p_llm_test, cfg)

    # -------- 5. Dump --------
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "final_metrics.json", "w") as f:
        json.dump({
            "classical_best": best_name,
            "ensemble": {
                "weight_classical": cfg.weight_classical,
                "threshold": cfg.threshold,
            },
            "test_metrics": {k: (v if not hasattr(v, "tolist") else v)
                             for k, v in final.items()},
        }, f, indent=2)
    print(f"\nResults saved to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
