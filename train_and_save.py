"""Train the two final models once and save them for the app.

Same steps and settings as Team27_week3_modellinggg.ipynb, packed into a
scikit-learn Pipeline so the app can pass raw input values.
Run:  python train_and_save.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from features import CAT_COLS, NUM_COLS, prepare

RANDOM_STATE = 42


def load_data():
    df = pd.read_csv("garments_worker_productivity.csv")
    df["month"] = pd.to_datetime(df["date"], format="%m/%d/%Y").dt.month
    X = df.drop(columns=["actual_productivity", "date"])
    y = df["actual_productivity"]
    return X, y


def make_pipeline(model):
    pre = ColumnTransformer([
        ("scale", StandardScaler(), NUM_COLS),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline([
        ("prepare", FunctionTransformer(prepare)),
        ("preprocess", pre),
        ("model", model),
    ])


MODELS = {
    "Linear Regression (baseline)": lambda: LinearRegression(),
    "Decision Tree (depth 6, leaf 10)": lambda: DecisionTreeRegressor(
        max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
    "KNN (k=7, distance)": lambda: KNeighborsRegressor(n_neighbors=7, weights="distance"),
}


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # time-based check: train on Jan-Feb, test on March
    early = X["month"] < 3
    Xt_tr, yt_tr, Xt_te, yt_te = X[early], y[early], X[~early], y[~early]

    results, fitted = {}, {}
    for name, make in MODELS.items():
        pipe = make_pipeline(make()).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv_r2 = cross_val_score(make_pipeline(make()), X_train, y_train, cv=kf, scoring="r2")
        cv_rmse = -cross_val_score(make_pipeline(make()), X_train, y_train, cv=kf,
                                   scoring="neg_root_mean_squared_error")
        time_pred = make_pipeline(make()).fit(Xt_tr, yt_tr).predict(Xt_te)
        results[name] = {
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_r2": float(r2_score(y_test, pred)),
            "train_r2": float(r2_score(y_train, pipe.predict(X_train))),
            "cv_r2_mean": float(cv_r2.mean()), "cv_r2_std": float(cv_r2.std()),
            "cv_rmse_mean": float(cv_rmse.mean()), "cv_rmse_std": float(cv_rmse.std()),
            "time_split_r2": float(r2_score(yt_te, time_pred)),
        }
        fitted[name] = pipe

    for name, r in results.items():
        print(f"{name:34s} test RMSE {r['test_rmse']:.4f}  MAE {r['test_mae']:.4f}  "
              f"R2 {r['test_r2']:.3f}  CV R2 {r['cv_r2_mean']:.3f}±{r['cv_r2_std']:.3f}  "
              f"time-split R2 {r['time_split_r2']:.3f}")

    knn = fitted["KNN (k=7, distance)"]
    tree = fitted["Decision Tree (depth 6, leaf 10)"]
    joblib.dump(knn, "knn_model.joblib")
    joblib.dump(tree, "tree_model.joblib")

    # tree feature importances, summed back to the original feature names
    names = tree.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(tree.named_steps["model"].feature_importances_, index=names)
    orig = imp.groupby(lambda n: next(c for c in NUM_COLS + CAT_COLS
                                      if n.split("__", 1)[1] == c
                                      or n.split("__", 1)[1].startswith(c + "_"))).sum()
    orig = orig.sort_values(ascending=False)
    print("\nTree feature importance:\n", orig.round(3).head(8))

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump({"models": results, "tree_importance": orig.round(4).to_dict(),
                   "n_train": len(X_train), "n_test": len(X_test)}, f, indent=2)
    print("\nSaved knn_model.joblib, tree_model.joblib, metrics.json")


if __name__ == "__main__":
    main()
