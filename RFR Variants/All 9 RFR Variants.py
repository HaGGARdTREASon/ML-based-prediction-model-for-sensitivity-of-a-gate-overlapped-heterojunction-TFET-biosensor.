import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


class LinearLeafRFR:
    def __init__(self, n_estimators=150, min_samples_leaf=25, max_samples=0.5, random_state=42):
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


# Load validation sheet.xlsx (all 4 sheets)
val_file = "validation sheet.xlsx"
val_xls = pd.ExcelFile(val_file)
val_dfs = {}
for sheet in val_xls.sheet_names:
    raw = pd.read_excel(val_file, sheet_name=sheet, header=1)
    val_dfs[sheet] = pd.DataFrame({
        "Hcav": pd.to_numeric(raw["Hcav"]),
        "ID_Bio": pd.to_numeric(raw["ID_BIO"]),
        "ID_Air": pd.to_numeric(raw["ID_AIR"]),
        "S_ID": pd.to_numeric(raw["S_ID"]),
        "Vth_Bio": pd.to_numeric(raw["Vth_BIO"]),
        "Vth_Air": pd.to_numeric(raw["Vth_AIR"]),
        "S_Vth": pd.to_numeric(raw["S_Vth"]),
    })

# Load original train/test datasets
orig_up_xls = pd.ExcelFile("dataset rampup.xlsx")
df_orig_up = pd.read_excel("dataset rampup.xlsx", sheet_name=orig_up_xls.sheet_names[0])

orig_dn_xls = pd.ExcelFile("dataset rampdown.xlsx")
df_orig_dn = pd.read_excel("dataset rampdown.xlsx", sheet_name=orig_dn_xls.sheet_names[0])


def get_rfr_variants(seed=42):
    return {
        "Default RFR (min_leaf=1)": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
        "Depth-Pruned RFR (max_depth=9)": RandomForestRegressor(n_estimators=200, max_depth=9, random_state=seed, n_jobs=-1),
        "Leaf-Reg RFR (min_leaf=15)": RandomForestRegressor(n_estimators=200, min_samples_leaf=15, random_state=seed, n_jobs=-1),
        "Leaf-Reg RFR (min_leaf=25)": RandomForestRegressor(n_estimators=200, min_samples_leaf=25, random_state=seed, n_jobs=-1),
        "Subsampled RFR (sub=0.35, leaf=8)": RandomForestRegressor(n_estimators=300, max_samples=0.35, min_samples_leaf=8, random_state=seed, n_jobs=-1),
        "Subsampled RFR (sub=0.25, leaf=5)": RandomForestRegressor(n_estimators=300, max_samples=0.25, min_samples_leaf=5, random_state=seed, n_jobs=-1),
        "Extra-Trees (ETR, min_leaf=4)": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=4, bootstrap=False, random_state=seed, n_jobs=-1),
        "Linear-Leaf RFR (sub=0.5, leaf=25)": LinearLeafRFR(n_estimators=150, min_samples_leaf=25, max_samples=0.5, random_state=seed),
        "Linear-Leaf RFR (sub=0.5, leaf=50)": LinearLeafRFR(n_estimators=150, min_samples_leaf=50, max_samples=0.5, random_state=seed),
    }


# 1) Single 80/20 split on S_ID & S_Vth -> validated on validation sheet ['ramp dw']
val_dw = val_dfs["ramp dw"]
X_val = val_dw[["Hcav"]].values

for src_name, df_src in [
    ("dataset rampup.xlsx (1% noise)", df_orig_up),
    ("dataset rampdown.xlsx (5% noise)", df_orig_dn),
]:
    X = df_src[["Hcav"]].values
    idx = np.arange(len(df_src))
    tr_i, te_i = train_test_split(idx, test_size=0.2, random_state=42)
    X_tr, X_te = X[tr_i], X[te_i]

    for target in ["S_ID", "S_Vth"]:
        y = df_src[target].values
        y_tr, y_te = y[tr_i], y[te_i]
        y_val = val_dw[target].values

        rows = []
        for name, model in get_rfr_variants(seed=42).items():
            model.fit(X_tr, y_tr)
            p_te = model.predict(X_te)
            p_val = model.predict(X_val)
            rows.append({
                "RFR Variant": name,
                "Test R2": r2_score(y_te, p_te),
                "Test RMSE": np.sqrt(mean_squared_error(y_te, p_te)),
                "Val R2": r2_score(y_val, p_val),
                "Val RMSE": np.sqrt(mean_squared_error(y_val, p_val)),
                "Val MAE": mean_absolute_error(y_val, p_val),
            })
        print(f"\n--- {src_name} | {target} -> Val ['ramp dw'] ---")
        print(pd.DataFrame(rows).sort_values("Val RMSE").to_string(index=False))

# 2) 5-seed average (seeds 42..46) on S_ID -> validated on validation sheet ['ramp dw']
y_val_sid = val_dw["S_ID"].values
for src_name, df_src in [
    ("dataset rampup.xlsx (1% noise)", df_orig_up),
    ("dataset rampdown.xlsx (5% noise)", df_orig_dn),
]:
    X = df_src[["Hcav"]].values
    y = df_src["S_ID"].values
    agg = {}
    for seed in [42, 43, 44, 45, 46]:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        variants_5s = {
            "Linear-Leaf RFR (leaf=30, sub=0.5)": LinearLeafRFR(n_estimators=100, min_samples_leaf=30, max_samples=0.5, random_state=seed),
            "Subsampled RFR (sub=0.35, leaf=8)": RandomForestRegressor(n_estimators=200, max_samples=0.35, min_samples_leaf=8, random_state=seed, n_jobs=-1),
            "Subsampled RFR (sub=0.25, leaf=5)": RandomForestRegressor(n_estimators=200, max_samples=0.25, min_samples_leaf=5, random_state=seed, n_jobs=-1),
            "Leaf-Reg RFR (min_leaf=15)": RandomForestRegressor(n_estimators=200, min_samples_leaf=15, random_state=seed, n_jobs=-1),
            "Leaf-Reg RFR (min_leaf=25)": RandomForestRegressor(n_estimators=200, min_samples_leaf=25, random_state=seed, n_jobs=-1),
            "Extra-Trees (ETR, min_leaf=4)": ExtraTreesRegressor(n_estimators=200, min_samples_leaf=4, bootstrap=False, random_state=seed, n_jobs=-1),
            "Depth-Pruned RFR (max_depth=9)": RandomForestRegressor(n_estimators=200, max_depth=9, random_state=seed, n_jobs=-1),
            "Default RFR (min_leaf=1)": RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1),
        }
        for vname, m in variants_5s.items():
            m.fit(X_tr, y_tr)
            p_te = m.predict(X_te)
            p_va = m.predict(X_val)
            agg.setdefault(vname, []).append((
                r2_score(y_te, p_te),
                np.sqrt(mean_squared_error(y_te, p_te)),
                r2_score(y_val_sid, p_va),
                np.sqrt(mean_squared_error(y_val_sid, p_va)),
                mean_absolute_error(y_val_sid, p_va),
            ))
    rows = [
        {
            "RFR Variant": vname,
            "Test R2": np.array(vals)[:, 0].mean(),
            "Test RMSE": np.array(vals)[:, 1].mean(),
            "Val R2": np.array(vals)[:, 2].mean(),
            "Val RMSE": np.array(vals)[:, 3].mean(),
            "Val MAE": np.array(vals)[:, 4].mean(),
        }
        for vname, vals in agg.items()
    ]
    print(f"\n=== 5-Seed Avg | {src_name} -> Val ['ramp dw'] S_ID ===")
    print(pd.DataFrame(rows).sort_values("Val RMSE").to_string(index=False))

# 3) 4-sheet mismatch check
X = df_orig_up[["Hcav"]].values
X_tr, X_te, y_tr, y_te = train_test_split(X, df_orig_up["S_ID"].values, test_size=0.2, random_state=42)
m_check = RandomForestRegressor(n_estimators=200, max_samples=0.35, min_samples_leaf=8, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
for sname, vdf in val_dfs.items():
    pv = m_check.predict(vdf[["Hcav"]].values)
    print(f"Val '{sname:7s}': Val R2={r2_score(vdf['S_ID'], pv):.4f}, Val RMSE={np.sqrt(mean_squared_error(vdf['S_ID'], pv)):.1f}")