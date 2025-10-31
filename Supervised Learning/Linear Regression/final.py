# final.py
import numpy as np
import pandas as pd
from joblib import load

MODEL_PATH = r"models\house_price_ridge.joblib"

def get_expected_columns(pipe):
    """Columns the preprocessor saw during fit."""
    prep = pipe.named_steps["prep"]
    # Newer sklearn:
    if hasattr(prep, "feature_names_in_"):
        return list(prep.feature_names_in_)
    # Fallback: collect from fitted transformers
    cols = []
    for name, _, used in getattr(prep, "transformers_", []):
        if isinstance(used, (list, np.ndarray, pd.Index)):
            cols.extend(list(used))
    # de-dup while preserving order
    seen, ordered = set(), []
    for c in cols:
        if c not in seen:
            seen.add(c); ordered.append(c)
    return ordered

def align_like_training(df, expected_cols):
    # Add missing as NaN
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan
    # Drop extras and reorder
    return df[expected_cols]

if __name__ == "__main__":
    # 🔧 Put your inputs here (you can keep it minimal)
    sample = pd.DataFrame([{
        "OverallQual": 8,
        "GrLivArea": 5000,
        "GarageCars": 5,
        "Neighborhood": "CollgCr",
        "KitchenQual": "Gd",
        "CentralAir": "N",
        "YearBuilt": 2025
    }])

    pipe = load(MODEL_PATH)
    expected = get_expected_columns(pipe)   # what the model expects
    sample_aligned = align_like_training(sample, expected)

    pred = pipe.predict(sample_aligned)[0]
    print(f"{pred}")
