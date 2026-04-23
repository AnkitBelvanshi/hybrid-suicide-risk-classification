"""
Soft-voting ensemble of (best classical model) + (fine-tuned LLM).

Formula
-------
    p_final(x) = w * p_classical(x) + (1 - w) * p_llm(x)
    y_final(x) = 1 if p_final(x) >= threshold else 0
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .evaluation import report


@dataclass
class EnsembleConfig:
    weight_classical: float     # w in the formula above
    threshold: float
    def combine(self, p_cls: np.ndarray, p_llm: np.ndarray) -> np.ndarray:
        return self.weight_classical * p_cls + (1 - self.weight_classical) * p_llm


def tune_ensemble(
    y_val: np.ndarray,
    p_cls_val: np.ndarray,
    p_llm_val: np.ndarray,
    weight_grid: list[float] = config.ENSEMBLE_WEIGHT_GRID,
    threshold_grid: list[float] | None = None,
) -> tuple[EnsembleConfig, pd.DataFrame]:
    if threshold_grid is None:
        threshold_grid = [i / 20 for i in range(4, 17)]   # 0.20 .. 0.80

    from sklearn.metrics import f1_score
    rows = []
    best = (None, -1.0)
    for w in weight_grid:
        p = w * p_cls_val + (1 - w) * p_llm_val
        for th in threshold_grid:
            yhat = (p >= th).astype(int)
            f1 = f1_score(y_val, yhat, pos_label=1)
            rows.append({"w": w, "threshold": th, "f1_pos": f1})
            if f1 > best[1]:
                best = (EnsembleConfig(w, th), f1)

    grid_df = pd.DataFrame(rows).sort_values("f1_pos", ascending=False)
    print(f"Best ensemble on val: w={best[0].weight_classical:.2f}, "
          f"threshold={best[0].threshold:.2f}, F1_pos={best[1]:.4f}")
    return best[0], grid_df


def evaluate_ensemble(
    y_test: np.ndarray,
    p_cls_test: np.ndarray,
    p_llm_test: np.ndarray,
    cfg: EnsembleConfig,
    title: str = "ENSEMBLE — test",
) -> dict:
    p = cfg.combine(p_cls_test, p_llm_test)
    yhat = (p >= cfg.threshold).astype(int)
    return report(y_test, yhat, p, title=title)
