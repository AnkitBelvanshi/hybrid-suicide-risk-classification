"""
Fine-tune Llama (or equivalent) with QLoRA for sequence classification.

Requires a GPU (or CPU fallback with USE_4BIT=False in config).
"""
from src.llm_finetuning import train
from src.preprocessing import load_splits

if __name__ == "__main__":
    splits = load_splits()
    train(splits)
