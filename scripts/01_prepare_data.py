from src.preprocessing import load_and_split, save_splits

if __name__ == "__main__":
    splits = load_and_split()
    save_splits(splits)
