"""Data loading for ensemble methods."""

import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(path, target_col="target", test_size=0.2):
    """Load and split dataset."""
    df = pd.read_csv(path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
