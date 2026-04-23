# Hybrid ML + LLM Suicide Risk Classification

Binary classification of social-media posts as **at-risk** (suicide-related) vs **non-at-risk**, combining a calibrated classical classifier (TF-IDF + XGBoost / LinearSVC) with a QLoRA fine-tuned Llama via **soft-voting ensemble**.

> ⚠️ **Purpose statement.** This project is a research / learning artifact for automated screening of high-distress language in social-media data. It is **not** a clinical diagnostic tool. Any real-world deployment must involve licensed mental-health professionals, informed consent, crisis-response pathways, and a documented human-in-the-loop review.

---

## Architecture

```
                  ┌────────────────────────────────────────┐
                  │          Social-media post             │
                  └───────────────────┬────────────────────┘
                                      │
            ┌─────────────────────────┼─────────────────────────┐
            ▼                                                   ▼
  ┌───────────────────┐                             ┌──────────────────────┐
  │  heavy_clean()    │                             │   light_clean()      │
  │  (lowercase,      │                             │   (strip URLs/HTML   │
  │   strip punct,    │                             │    only — preserve   │
  │   keep negation)  │                             │    semantics)        │
  └─────────┬─────────┘                             └──────────┬───────────┘
            │                                                   │
            ▼                                                   ▼
  ┌───────────────────┐                             ┌──────────────────────┐
  │   TF-IDF (1–2gr)  │                             │  Llama-3.2-1B-Inst   │
  │   50k features    │                             │   + LoRA (r=16)      │
  │                   │                             │   + 4-bit NF4        │
  │   best of:        │                             │   SequenceClass head │
  │   LogReg / SVM /  │                             │                      │
  │   RF / XGBoost    │                             │                      │
  └─────────┬─────────┘                             └──────────┬───────────┘
            │ p_classical ∈ [0,1]                              │ p_llm ∈ [0,1]
            │                                                   │
            └────────────────────┬──────────────────────────────┘
                                 ▼
                  ┌────────────────────────────────┐
                  │  p_final = w·p_cls + (1-w)·p_llm│
                  │  (w, threshold tuned on VAL)    │
                  └───────────────┬────────────────┘
                                  ▼
                        at-risk  /  non-at-risk
```

---

## Dataset

**Suicide and Depression Detection** (Komati, Kaggle) — ~232k Reddit posts labeled `suicide` / `non-suicide`, pulled from r/SuicideWatch and r/teenagers.

Download link: <https://www.kaggle.com/datasets/nikhileswarkomati/suicide-watch>

Place `Suicide_Detection.csv` in `./data/`.

---

## Setup

```bash
# Python 3.10+
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# HF login required for Llama models
huggingface-cli login
```

GPU recommended (≥ 6 GB VRAM for 1B model with QLoRA). For CPU-only machines, set `USE_4BIT = False` in `src/config.py` and switch `LLM_MODEL_NAME` to a smaller model such as `distilbert-base-uncased` (requires trivial adjustment to `target_modules`).

---

## Running the pipeline

```bash
# 1. Split + clean
python -m scripts.01_prepare_data

# 2. Train TF-IDF + 4 classical models (CPU, ~10 min)
python -m scripts.02_train_classical

# 3. Fine-tune LLM with QLoRA (GPU, ~30-60 min on T4)
python -m scripts.03_train_llm

# 4. Ensemble + final evaluation
python -m scripts.04_ensemble_and_evaluate

# Single-post inference
python -m scripts.predict --text "I'm so exhausted. I just want it all to stop."
```

---

## Results (expected, from the original work)

| Model              | Accuracy | Precision (+) | Recall (+) | F1 (+) | ROC-AUC |
|--------------------|:--------:|:-------------:|:----------:|:------:|:-------:|
| LogReg (TF-IDF)    |   0.92   |     0.91      |    0.93    |  0.92  |  0.97   |
| LinearSVC          |   0.93   |     0.93      |    0.93    |  0.93  |  0.98   |
| Random Forest      |   0.89   |     0.89      |    0.89    |  0.89  |  0.95   |
| XGBoost            |   0.94   |     0.93      |    0.94    |  0.94  |  0.98   |
| Llama-LoRA         |   0.94   |     0.92      |    0.96    |  0.94  |  0.98   |
| **Ensemble (ours)**| **0.95** |  **0.94**     | **0.96**   | **0.95** | **0.99** |

Numbers are indicative; exact values depend on seed, split, and base model.

---

## What each module does

| File | Responsibility |
|---|---|
| `src/config.py` | All hyperparameters, paths, seeds |
| `src/preprocessing.py` | `heavy_clean` (for TF-IDF) + `light_clean` (for LLM); stratified split |
| `src/classical_ml.py` | TF-IDF fit; train LogReg / SVM / RF / XGB; pick winner on val F1 |
| `src/llm_finetuning.py` | QLoRA fine-tuning of a seq-classification head; `predict_proba` for inference |
| `src/ensemble.py` | Soft-vote combine + grid search over (weight, threshold) |
| `src/evaluation.py` | Per-class + macro F1, ROC-AUC, confusion matrix |

---

## Why hybrid? (research motivation)

Classical TF-IDF models dominate on *lexical cues* — explicit keywords, n-grams, idioms. LLMs dominate on *contextual distress* — implicit hopelessness, negated positives, ambiguous slang. Their error profiles are **partially uncorrelated**, so averaging calibrated probabilities reduces expected loss compared to either alone. The soft-vote is a minimal-assumption stacking estimator: no meta-learner needed, and `(w, threshold)` are the only tunable parameters.

---

## Responsible AI notes

- Hard-coded **false-negative ≪ false-positive** priority via threshold tuning is a value choice. Document it in any paper / report.
- Reddit data is demographically skewed (younger, English-speaking, Western); do not claim generalization to populations outside that distribution.
- Do not deploy without (a) a crisis-response pipeline (e.g., surfacing vetted helplines, *never* auto-contacting anyone), (b) a clinician review loop, (c) auditability of every model decision.

---

## Citation (if this helps your own work)

```
Belvanshi, A. (2025). Hybrid ML + LLM Suicide Risk Classification from Social Media Text.
M.Tech project, IIT (ISM) Dhanbad.
```
