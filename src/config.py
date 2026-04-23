"""
Single source of truth for every hyperparameter, path, and random seed.
"""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RAW_CSV = DATA_DIR / "Suicide_Detection.csv"          # downloaded from Kaggle
PROCESSED_DIR = DATA_DIR / "processed"

# ---------- Reproducibility ----------
SEED = 42

# ---------- Data split ----------
TEST_SIZE = 0.15          # held-out final test (never touched during tuning)
VAL_SIZE = 0.15           # validation (used for ensemble weight tuning)
MAX_SAMPLES = None

# ---------- Classical ML ----------
TFIDF_MAX_FEATURES = 50_000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95

# XGBoost
XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "tree_method": "hist",     # fast CPU; use "gpu_hist" if GPU available
    "random_state": SEED,
    "n_jobs": -1,
}

# ---------- LLM fine-tuning ----------
LLM_MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"   # swap to 3B/7B if GPU allows
LLM_MAX_LEN = 256
LLM_BATCH_SIZE = 4
LLM_GRAD_ACCUM = 8
LLM_LR = 2e-4                 # higher LR is standard for LoRA
LLM_EPOCHS = 2
LLM_WARMUP_RATIO = 0.03
LLM_WEIGHT_DECAY = 0.01

# LoRA config
LORA_R = 16                   # rank of the update matrices
LORA_ALPHA = 32               # scaling; common to set alpha = 2 * r
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # attention only

# 4-bit quantization (QLoRA)
USE_4BIT = True
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"
BNB_4BIT_QUANT_TYPE = "nf4"   # NormalFloat4 

# ---------- Ensemble ----------
# Grid searched over validation set; see ensemble.py
ENSEMBLE_WEIGHT_GRID = [i / 10 for i in range(0, 11)]   # 0.0, 0.1, ..., 1.0

# ---------- Labels ----------
LABEL2ID = {"non-suicide": 0, "suicide": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
