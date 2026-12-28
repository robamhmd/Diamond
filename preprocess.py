"""Preprocessing shared by train.py and app.py, so both treat data identically."""
import numpy as np
import pandas as pd

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
# Quality scales are ordered (worst -> best), so they are encoded as ranks.
ORDINAL = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": ["J", "I", "H", "G", "F", "E", "D"],
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
FEATURES = NUMERIC + list(ORDINAL)


def encode(df: pd.DataFrame) -> np.ndarray:
    """Turn raw columns into an unscaled numeric matrix (nothing is learned here)."""
    cols = [df[c].to_numpy(dtype=float) for c in NUMERIC]
    for name, order in ORDINAL.items():
        ranks = df[name].map({v: i for i, v in enumerate(order)})
        if ranks.isna().any():
            raise ValueError(f"Unknown value in column '{name}'")
        cols.append(ranks.to_numpy(dtype=float))
    return np.column_stack(cols)


def scale(matrix: np.ndarray, stats: dict) -> np.ndarray:
    """Standardise with the mean and std measured on the TRAINING set."""
    return ((matrix - np.array(stats["x_mean"])) / np.array(stats["x_std"])).astype("float32")


def to_dollars(z: np.ndarray, stats: dict) -> np.ndarray:
    """Undo target standardisation and the log transform."""
    return np.exp(np.asarray(z, dtype=float) * stats["y_std"] + stats["y_mean"])
