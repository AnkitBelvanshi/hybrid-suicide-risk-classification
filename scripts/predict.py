"""
Inference on a single post or a text file (one post per line).

"""
import argparse
import json
from pathlib import Path

import numpy as np

from src import config
from src.classical_ml import load_classical
from src.llm_finetuning import predict_proba as llm_predict_proba
from src.preprocessing import heavy_clean, light_clean


def predict(texts: list[str], w: float = 0.4, threshold: float = 0.45):
    cls = load_classical()
    best_model = cls["models"][cls["best"]]
    vec = cls["vectorizer"]

    X = vec.transform([heavy_clean(t) for t in texts])
    p_cls = best_model.predict_proba(X)[:, 1]
    p_llm = llm_predict_proba([light_clean(t) for t in texts],
                              config.MODELS_DIR / "llm" / "best")

    p_final = w * p_cls + (1 - w) * p_llm
    pred = (p_final >= threshold).astype(int)
    return [
        {
            "text": t,
            "p_classical": float(pc),
            "p_llm": float(pl),
            "p_final": float(pf),
            "label": config.ID2LABEL[int(y)],
        }
        for t, pc, pl, pf, y in zip(texts, p_cls, p_llm, p_final, pred)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", type=str)
    g.add_argument("--file", type=str)
    parser.add_argument("--w", type=float, default=0.4)
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    if args.text:
        texts = [args.text]
    else:
        texts = [ln.strip() for ln in Path(args.file).read_text().splitlines() if ln.strip()]

    results = predict(texts, w=args.w, threshold=args.threshold)
    print(json.dumps(results, indent=2))
