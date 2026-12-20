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

# Uses the same LinearLeafRFR class shown above (with n_estimators=80, min_samples_leaf=30, max_samples=0.5)

raw_dw = pd.read_excel("validation sheet.xlsx", sheet_name="ramp dw", header=1)
val_dw = pd.DataFrame({
    "Hcav": pd.to_numeric(raw_dw["Hcav"]),
    "S_ID": pd.to_numeric(raw_dw["S_ID"]),
    "S_Vth": pd.to_numeric(raw_dw["S_Vth"]),
})

df_orig_up = pd.read_excel("dataset rampup.xlsx", sheet_name=pd.ExcelFile("dataset rampup.xlsx").sheet_names[0])
df_orig_dn = pd.read_excel("dataset rampdown.xlsx", sheet_name=pd.ExcelFile("dataset rampdown.xlsx").sheet_names[0])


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
    rows = [
        {
            "Model": mname,
            "Test RMSE": np.array(vals)[:, 1].mean(),
            "Val R2": np.array(vals)[:, 2].mean(),
            "Val RMSE": np.array(vals)[:, 3].mean(),
            "Interior RMSE": np.array(vals)[:, 5].mean(),
            "Edge RMSE": np.array(vals)[:, 6].mean(),
        }
        for mname, vals in agg.items()
    ]
    print(f"\n=== 3-Seed Avg: {src_name} -> Val ['ramp dw'] S_ID ===")
    print(pd.DataFrame(rows).sort_values("Val RMSE").to_string(index=False))