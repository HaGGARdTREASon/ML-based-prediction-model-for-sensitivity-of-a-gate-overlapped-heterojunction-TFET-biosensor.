"""
train_test_and_validation_all_models.py
=======================================
Exact code executed on:
  - Train/Test files (80/20 split, 3-seed avg: seeds 42, 43, 44):
      dataset rampup.xlsx (1% noise) and dataset rampdown.xlsx (5% noise)
  - Validation file:
      validation sheet.xlsx (sheet: 'ramp dw')

Compares Linear-Leaf RFR, Subsampled RFR, Default RFR, GBR (tuned & default),
HistGBR (XGBoost-hist equivalent), and KNN (uniform & distance), reporting:
Test RMSE, Val R2, Val RMSE, Interior RMSE (9.1–10.9 nm), and Edge RMSE (9.0 & 11.0 nm).
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


class LinearLeafRFR:
    def __init__(self, n_estimators=80, min_samples_leaf=30, max_samples=0.5, random_state=42):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X, y)
        x_flat = np.asarray(X).ravel()
        leaf_ids = self.rf_.apply(X)
        self.leaf_models_ = []
        for t in range(self.n_estimators):
            lids = leaf_ids[:, t]
            tree_dict = {}
            for lid in np.unique(lids):
                mask = lids == lid
                xm, ym = x_flat[mask], y[mask]
                if len(xm) >= 2 and np.std(xm) > 1e-12:
                    xm_m, ym_m = xm.mean(), ym.mean()
                    slope = np.dot(xm - xm_m, ym - ym_m) / np.dot(xm - xm_m, xm - xm_m)
                    tree_dict[lid] = (slope, ym_m - slope * xm_m)
                else:
                    tree_dict[lid] = (0.0, ym.mean())
            self.leaf_models_.append(tree_dict)
        return self

    def predict(self, X):
        x_flat = np.asarray(X).ravel()
        leaf_ids = self.rf_.apply(X)
        preds = np.zeros(len(x_flat), dtype=float)
        for t, tree_dict in enumerate(self.leaf_models_):
            lids = leaf_ids[:, t]
            for lid in np.unique(lids):
                mask = lids == lid
                slope, intercept = tree_dict[lid]
                preds[mask] += slope * x_flat[mask] + intercept
        return preds / len(self.leaf_models_)


# Load validation sheet ('ramp dw')
val_file = "validation sheet.xlsx"
raw_dw = pd.read_excel(val_file, sheet_name="ramp dw", header=1)
val_dw = pd.DataFrame({
    "Hcav": pd.to_numeric(raw_dw["Hcav"]),
    "S_ID": pd.to_numeric(raw_dw["S_ID"]),
    "S_Vth": pd.to_numeric(raw_dw["S_Vth"]),
})

# Load original train/test datasets
orig_up_xls = pd.ExcelFile("dataset rampup.xlsx")
df_orig_up = pd.read_excel("dataset rampup.xlsx", sheet_name=orig_up_xls.sheet_names[0])

orig_dn_xls = pd.ExcelFile("dataset rampdown.xlsx")
df_orig_dn = pd.read_excel("dataset rampdown.xlsx", sheet_name=orig_dn_xls.sheet_names[0])


def get_models(seed=42):
    return {
        "Linear-Leaf RFR (leaf=30, sub=0.5)": LinearLeafRFR(n_estimators=80, min_samples_leaf=30, max_samples=0.5, random_state=seed),
        "Subsampled RFR (sub=0.35, leaf=8)": RandomForestRegressor(n_estimators=150, max_samples=0.35, min_samples_leaf=8, random_state=seed, n_jobs=-1),
        "Default RFR (min_leaf=1)": RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=-1),
        "GBR (tuned: 250, depth=4, lr=0.05)": GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, min_samples_leaf=15, subsample=0.8, random_state=seed),
        "GBR (default: 100, depth=3, lr=0.1)": GradientBoostingRegressor(random_state=seed),
        "HistGBR (XGB-hist equiv., tuned)": HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=31, min_samples_leaf=20, learning_rate=0.05, l2_regularization=1.0, max_bins=255, random_state=seed),
        "KNN (k=40, uniform)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=40, weights="uniform")),
        "KNN (k=25, uniform)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25, weights="uniform")),
        "KNN (k=40, distance)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=40, weights="distance")),
    }


X_val_dw = val_dw[["Hcav"]].values
y_val_dw = val_dw["S_ID"].values

for src_name, df_src in [
    ("Original dataset rampup.xlsx (1% noise)", df_orig_up),
    ("Original dataset rampdown.xlsx (5% noise)", df_orig_dn),
]:
    X = df_src[["Hcav"]].values
    y = df_src["S_ID"].values
    agg = {}
    for seed in [42, 43, 44]:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        for mname, m in get_models(seed).items():
            m.fit(X_tr, y_tr)
            p_te = m.predict(X_te)
            p_va = m.predict(X_val_dw)
            agg.setdefault(mname, []).append((
                r2_score(y_te, p_te),
                np.sqrt(mean_squared_error(y_te, p_te)),
                r2_score(y_val_dw, p_va),
                np.sqrt(mean_squared_error(y_val_dw, p_va)),
                mean_absolute_error(y_val_dw, p_va),
                np.sqrt(mean_squared_error(y_val_dw[1:-1], p_va[1:-1])),
                np.sqrt(mean_squared_error(y_val_dw[[0, -1]], p_va[[0, -1]])),
            ))

    rows = []
    for mname, vals in agg.items():
        arr = np.array(vals)
        rows.append({
            "Model": mname,
            "Test RMSE": arr[:, 1].mean(),
            "Val R2": arr[:, 2].mean(),
            "Val RMSE": arr[:, 3].mean(),
            "Interior RMSE": arr[:, 5].mean(),
            "Edge RMSE": arr[:, 6].mean(),
        })
    res = pd.DataFrame(rows).sort_values("Val RMSE")
    print(f"\n=== 3-Seed Avg: {src_name} -> Val ['ramp dw'] S_ID ===")
    print(res.to_string(index=False))
