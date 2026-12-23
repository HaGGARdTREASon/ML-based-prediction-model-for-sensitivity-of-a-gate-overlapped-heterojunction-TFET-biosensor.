"""
03_run_table5_split_ratios.py
=============================
Reproduces Table 5 (Table 5 - Regenerated-v2.docx): evaluates the Fine-Tuned
Random Forest Regressor (n_estimators=600, max_samples=0.05, min_samples_leaf=6,
max_depth=7) across 50:50, 60:40, 70:30, 80:20, and 90:10 train/test ratios
on all four 10%-of-std noise biosensor datasets and both targets (S_ID, S_Vth).
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

DATASET_CANDIDATES = [
    ("Concave", ["concave.xlsx", "concave_10pct.xlsx"]),
    ("Convex", ["convex.xlsx", "convex_10pct.xlsx"]),
    ("Ramp-down", ["rampdown.xlsx", "rampdown_10pct.xlsx"]),
    ("Ramp-up", ["rampup.xlsx", "rampup_10pct.xlsx"]),
]

SPLITS = [
    (50, 50, 0.50),
    (60, 40, 0.40),
    (70, 30, 0.30),
    (80, 20, 0.20),
    (90, 10, 0.10),
]


def resolve_datasets(data_dir: str = ".") -> list:
    resolved = []
    for ds_name, candidates in DATASET_CANDIDATES:
        found = next((os.path.join(data_dir, c) for c in candidates if os.path.exists(os.path.join(data_dir, c))), None)
        if found is None:
            raise FileNotFoundError(f"Missing dataset for {ds_name}. Tried: {candidates}")
        resolved.append((ds_name, found))
    return resolved


def run_table5_splits(data_dir: str = ".") -> pd.DataFrame:
    datasets = resolve_datasets(data_dir)
    rows = []
    for ds_name, fname in datasets:
        xls = pd.ExcelFile(fname)
        df = pd.read_excel(fname, sheet_name=xls.sheet_names[0])
        X = df[["Hcav"]].values

        for target_col, target_label in [("S_ID", "Id"), ("S_Vth", "Vth")]:
            y = df[target_col].values
            for tr_pct, te_pct, test_size in SPLITS:
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)
                sc = MinMaxScaler().fit(y_tr.reshape(-1, 1))
                y_tr_s = sc.transform(y_tr.reshape(-1, 1)).ravel()
                y_te_s = sc.transform(y_te.reshape(-1, 1)).ravel()

                model = RandomForestRegressor(
                    n_estimators=600,
                    max_samples=0.05,
                    min_samples_leaf=6,
                    max_depth=7,
                    criterion="squared_error",
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1,
                )
                model.fit(X_tr, y_tr_s)

                p_te_s = model.predict(X_te)
                p_tr_s = model.predict(X_tr)
                p_te_phys = sc.inverse_transform(p_te_s.reshape(-1, 1)).ravel()
                p_tr_phys = sc.inverse_transform(p_tr_s.reshape(-1, 1)).ravel()

                mse = float(mean_squared_error(y_te_s, p_te_s))
                rows.append({
                    "Dataset": ds_name,
                    "Target": target_label,
                    "Train": tr_pct,
                    "Test": te_pct,
                    "MAE": float(mean_absolute_error(y_te_s, p_te_s)),
                    "R2": float(r2_score(y_te_s, p_te_s)),
                    "MSE": mse,
                    "RMSE": float(np.sqrt(mse)),
                    "Accuracy": float((1.0 - mean_absolute_percentage_error(y_te, p_te_phys)) * 100.0),
                    "Train_R2": float(r2_score(y_tr_s, p_tr_s)),
                    "Train_Accuracy": float((1.0 - mean_absolute_percentage_error(y_tr, p_tr_phys)) * 100.0),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t0 = time.perf_counter()
    df_t5 = run_table5_splits(".")
    df_t5.to_csv("table5_10pct_results.csv", index=False)

    ov = (
        df_t5.groupby(["Train", "Test"])[["MAE", "R2", "MSE", "RMSE", "Accuracy", "Train_R2", "Train_Accuracy"]]
        .mean()
        .reset_index()
        .sort_values("Train")
    )
    print(f"Completed 40 runs in {time.perf_counter() - t0:.1f}s")
    print("\n=== TABLE 5 SUMMARY: RFR (Fine-Tuned, 10% Noise) ===")
    print(ov.to_string(index=False))
