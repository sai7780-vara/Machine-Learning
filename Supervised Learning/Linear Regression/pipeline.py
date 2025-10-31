import argparse
import os
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.compose import TransformedTargetRegressor


def build_preprocessor():
    num_sel = selector(dtype_include=np.number)
    cat_sel = selector(dtype_exclude=np.number)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_sel),
        ("cat", cat_pipe, cat_sel),
    ])


def build_model():
    alphas = np.logspace(-3, 3, 25)
    ridge = RidgeCV(alphas=alphas, store_cv_results=True)

    return TransformedTargetRegressor(
        regressor=ridge,
        func=np.log1p,
        inverse_func=np.expm1
    )


def build_pipeline():
    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", build_model())
    ])


def train_and_evaluate(df: pd.DataFrame, target: str) -> Pipeline:
    X, y = df.drop(columns=[target]), df[target]
    pipe = build_pipeline()
    neg_rmse = cross_val_score(pipe, X, y, scoring="neg_root_mean_squared_error", cv=5, n_jobs=-1)
    print(f"CV RMSE: mean={-neg_rmse.mean():.4f}, std={neg_rmse.std():.4f}")
    pipe.fit(X, y)
    return pipe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/train.csv")
    parser.add_argument("--target", default="SalePrice")
    parser.add_argument("--save_path", default="models/house_price_ridge.joblib")
    parser.add_argument("--predict_path", default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--output_path", default="predictions.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    if args.predict_path:
        model_path = args.model_path or args.save_path
        pipe = load(model_path)
        df_pred = pd.read_csv(args.predict_path)
        ids = df_pred.get("Id", pd.Series(np.arange(len(df_pred))))
        preds = pipe.predict(df_pred)
        pd.DataFrame({"Id": ids, "SalePrice": preds}).to_csv(args.output_path, index=False)
        print(f"Wrote predictions to {args.output_path}")
        return

    df = pd.read_csv(args.data_path)
    pipe = train_and_evaluate(df, args.target)
    dump(pipe, args.save_path)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    main()