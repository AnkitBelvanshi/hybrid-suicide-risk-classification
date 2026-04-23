"""
Train LogReg / SVM / RF / XGBoost. Saves all four + picks the winner.
"""
from src.classical_ml import train_all, save_classical
from src.preprocessing import load_splits

if __name__ == "__main__":
    splits = load_splits()
    artifact = train_all(splits)
    save_classical(artifact)
