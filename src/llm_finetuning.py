"""
Fine-tune a Llama / Flan-T5 style model with (Q)LoRA on suicide-risk
classification. We use AutoModelForSequenceClassification (not causal-LM
with text generation) because:

  (a) Classification head gives us clean logits -> softmax probabilities
      for the soft-vote ensemble. No output parsing needed.
  (b) Much faster training & inference than generating "suicide"/"non-suicide"
      tokens.
  (c) Empirically matches or beats the generation approach for binary
      classification on this dataset.

QLoRA RECIPE (Dettmers et al., 2023):
  - Load base model in 4-bit NF4 with double quantization.
  - Add LoRA adapters on attention q/k/v/o projections.
  - Train only adapter params (~0.3% of total). Base model stays frozen.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from . import config
from .evaluation import compute_metrics_hf


# --------------------------------------------------------------------- #
# Tokenization
# --------------------------------------------------------------------- #
def build_tokenizer(model_name: str = config.LLM_MODEL_NAME):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    # Llama tokenizers have no pad token by default — use eos as pad.
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    return tok


def tokenize_dataset(df: pd.DataFrame, tok, max_len: int = config.LLM_MAX_LEN) -> Dataset:
    ds = Dataset.from_pandas(
        df[["text_raw", "label"]].rename(columns={"text_raw": "text"}),
        preserve_index=False,
    )

    def _tok(batch):
        return tok(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding=False,   # dynamic padding via collator
        )

    ds = ds.map(_tok, batched=True, remove_columns=["text"])
    ds = ds.rename_column("label", "labels")
    return ds


# --------------------------------------------------------------------- #
# Model loading (QLoRA)
# --------------------------------------------------------------------- #
def build_model(model_name: str = config.LLM_MODEL_NAME, num_labels: int = 2):
    bnb_cfg = None
    if config.USE_4BIT and torch.cuda.is_available():
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE),
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        quantization_config=bnb_cfg,
        device_map="auto" if torch.cuda.is_available() else None,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )
    # Important for padding + classification head on decoder-only models
    # model.config.pad_token_id = model.config.eos_token_id
    # Llama-3 defines eos_token_id as a list of 3 ids — pick the first for padding
    eos_id = model.config.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0]
    model.config.pad_token_id = eos_id
    
    if bnb_cfg is not None:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=config.LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()   # sanity check: should be ~0.1-0.5%
    return model


# --------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------- #
def train(splits: dict[str, pd.DataFrame],
          out_dir: Path = config.MODELS_DIR / "llm",
          model_name: str = config.LLM_MODEL_NAME):
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = build_tokenizer(model_name)
    train_ds = tokenize_dataset(splits["train"], tok)
    val_ds = tokenize_dataset(splits["val"], tok)

    model = build_model(model_name)

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=config.LLM_EPOCHS,
        per_device_train_batch_size=config.LLM_BATCH_SIZE,
        per_device_eval_batch_size=config.LLM_BATCH_SIZE * 2,
        gradient_accumulation_steps=config.LLM_GRAD_ACCUM,
        learning_rate=config.LLM_LR,
        warmup_ratio=config.LLM_WARMUP_RATIO,
        weight_decay=config.LLM_WEIGHT_DECAY,
        lr_scheduler_type="cosine",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported() and torch.cuda.is_available(),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_pos",
        greater_is_better=True,
        report_to="none",             # set to "wandb" if using W&B
        seed=config.SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,         # tokenizer
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics_hf,
    )

    trainer.train()
    trainer.save_model(str(out_dir / "best"))
    tok.save_pretrained(str(out_dir / "best"))
    print(f"Saved LoRA adapters + tokenizer to {out_dir / 'best'}")
    return trainer


# --------------------------------------------------------------------- #
# Inference -> probability vector (for the ensemble)
# --------------------------------------------------------------------- #
@torch.no_grad()
def predict_proba(texts: list[str], model_dir: Path, batch_size: int = 32) -> np.ndarray:
    """
    Returns P(label=1) for each input text.
    Loads the LoRA adapter on top of the base model.
    """
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(model_dir)
    base = AutoModelForSequenceClassification.from_pretrained(
        config.LLM_MODEL_NAME,
        num_labels=2,
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )
    # base.config.pad_token_id = tok.pad_token_id or tok.eos_token_id
    # Same Llama-3 quirk: normalize list → int
    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id
    if isinstance(pad_id, (list, tuple)):
        pad_id = pad_id[0]
    base.config.pad_token_id = pad_id
    
    model = PeftModel.from_pretrained(base, model_dir).eval()

    device = next(model.parameters()).device
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True,
                  max_length=config.LLM_MAX_LEN, return_tensors="pt").to(device)
        logits = model(**enc).logits                  # (B, 2)
        p = torch.softmax(logits, dim=-1)[:, 1]       # P(class=1)
        probs.append(p.float().cpu().numpy())
    return np.concatenate(probs)
