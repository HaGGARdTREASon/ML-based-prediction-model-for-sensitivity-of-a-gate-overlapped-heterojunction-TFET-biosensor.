"""
02_algorithms_and_hyperparameter_tuning.py
==========================================
Exact final 5-model biosensor sensitivity benchmark (Table 4 - Regenerated-v2.docx)
and hyperparameter tuning routines on the 4 curated 10%-of-std noise datasets:

  1. RFR  : Fine-Tuned RandomForestRegressor
            (n_estimators=600, max_samples=0.05, min_samples_leaf=6, max_depth=7)
  2. GBR  : GradientBoostingRegressor
            (n_estimators=200, max_depth=4, learning_rate=0.05, min_samples_leaf=20, subsample=0.8)
  3. XGBR : HistGradientBoostingRegressor (exact offline hist equivalent;
            set use_real_xgboost=True if `xgboost` is installed)
  4. KNN  : StandardScaler + KNeighborsRegressor(n_neighbors=30, weights="uniform")
  5. SVR  : TransformedTargetRegressor(StandardScaler + SVR(C=1.0, gamma="scale", epsilon=0.1))

Dataset auto-detection:
  Automatically reads concave.xlsx / convex.xlsx / rampdown.xlsx / rampup.xlsx
  (from biosensor_4_datasets_10pct_noise.zip), or falls back to *_10pct.xlsx.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

DATASET_CANDIDATES = [
    ("Concave", ["concave.xlsx", "concave_10pct.xlsx"]),
    ("Convex", ["convex.xlsx", "convex_10pct.xlsx"]),
    ("Ramp-down", ["rampdown.xlsx", "rampdown_10pct.xlsx"]),
    ("Ramp-up", ["rampup.xlsx", "rampup_10pct.xlsx"]),
]

BASE_DATA = {
    "Hcav": np.round(np.arange(9.0, 11.05, 0.1), 1),
    "ID_Bio": [
        1.395618e-07, 1.439469e-07, 1.340006e-07, 1.298067e-07, 1.290864e-07,
        1.227918e-07, 1.167146e-07, 1.198976e-07, 1.179163e-07, 1.085962e-07,
        1.069602e-07, 1.060554e-07, 1.045353e-07, 9.775959e-08, 9.879842e-08,
        9.421532e-08, 8.866462e-08, 8.684788e-08, 8.138044e-08, 7.922272e-08,
        7.410497e-08,
    ],
    "ID_Air": [
        9.869568e-11, 9.178216e-11, 8.410129e-11, 7.955174e-11, 7.264454e-11,
        6.775877e-11, 6.322108e-11, 5.906070e-11, 5.635052e-11, 5.167100e-11,
        4.930284e-11, 4.528094e-11, 4.327142e-11, 3.995700e-11, 3.751168e-11,
        3.520944e-11, 3.292894e-11, 3.160158e-11, 2.924919e-11, 2.796936e-11,
        2.591645e-11,
    ],
    "Vth_Bio": [
        0.355068, 0.354972, 0.355141, 0.355468, 0.355371,
        0.355607, 0.355842, 0.355748, 0.355970, 0.356202,
        0.356429, 0.356334, 0.356557, 0.356696, 0.356692,
        0.356906, 0.357201, 0.357387, 0.357512, 0.357787,
        0.358028,
    ],
    "Vth_Air": [
        0.367170, 0.367299, 0.367410, 0.367549, 0.367673,
        0.367792, 0.367913, 0.368029, 0.368140, 0.368256,
        0.368360, 0.368471, 0.368573, 0.368666, 0.368770,
        0.368873, 0.368985, 0.369080, 0.369165, 0.369270,
        0.369354,
    ],
}


def resolve_datasets(data_dir: str = ".") -> list:
    """Resolve dataset filepaths (prefers concave.xlsx, falls back to concave_10pct.xlsx)."""
    resolved = []
    for ds_name, candidates in DATASET_CANDIDATES:
        found = None
        for c in candidates:
            full = os.path.join(data_dir, c)
            if os.path.exists(full):
                found = full
                break
        if found is None:
            raise FileNotFoundError(
                f"Could not find dataset for {ds_name}. Tried: {candidates} inside '{data_dir}'. "
                "Unzip biosensor_4_datasets_10pct_noise.zip or run 01_generate_10pct_noise_datasets.py first."
            )
        resolved.append((ds_name, found))
    return resolved


def load_excel_first_sheet(filepath: str) -> pd.DataFrame:
    xls = pd.ExcelFile(filepath)
    return pd.read_excel(filepath, sheet_name=xls.sheet_names[0])


def compute_clean_curves(hcav_values: np.ndarray) -> dict:
    """Linearly interpolate the noise-free 21-point ground-truth curve."""
    h = np.asarray(hcav_values, dtype=float).ravel()
    id_bio = interp1d(BASE_DATA["Hcav"], BASE_DATA["ID_Bio"], kind="linear")(h)
    id_air = interp1d(BASE_DATA["Hcav"], BASE_DATA["ID_Air"], kind="linear")(h)
    vth_bio = interp1d(BASE_DATA["Hcav"], BASE_DATA["Vth_Bio"], kind="linear")(h)
    vth_air = interp1d(BASE_DATA["Hcav"], BASE_DATA["Vth_Air"], kind="linear")(h)
    return {
        "S_ID": (id_bio - id_air) / id_air,
        "S_Vth": (vth_air - vth_bio) / vth_air,
    }


def build_models(use_real_xgboost: bool = False, random_state: int = 42) -> dict:
    """
    Returns the exact 5 models used to produce Table 4 - Regenerated-v2.docx.
    """
    xgbr = None
    if use_real_xgboost:
        try:
            from xgboost import XGBRegressor

            xgbr = XGBRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                min_child_weight=30,
                subsample=0.8,
                reg_lambda=1.0,
                tree_method="hist",
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
            )
        except ImportError:
            print("[WARNING] xgboost not installed; falling back to HistGradientBoostingRegressor.")

    if xgbr is None:
        xgbr = HistGradientBoostingRegressor(
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=random_state,
        )

    return {
        "RFR": RandomForestRegressor(
            n_estimators=600,
            max_samples=0.05,
            min_samples_leaf=6,
            max_depth=7,
            criterion="squared_error",
            bootstrap=True,
            oob_score=True,
            random_state=random_state,
            n_jobs=-1,
        ),
        "GBR": GradientBoostingRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=20,
            subsample=0.8,
            random_state=random_state,
        ),
        "XGBR": xgbr,
        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=30, weights="uniform"),
        ),
        "SVR": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1, cache_size=250),
            ),
            transformer=StandardScaler(),
        ),
    }


def tune_rfr_oob(X_tr: np.ndarray, y_tr_s: np.ndarray, random_state: int = 42) -> tuple:
    """
    Two-stage Out-of-Bag (OOB) hyperparameter sweep for RandomForestRegressor
    strictly on the 80% training split (zero test-set leakage).
    """
    coarse = []
    for sub in [None, 0.5, 0.35, 0.25, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05]:
        for leaf in [5, 6, 8, 10, 12, 15, 25, 35, 50]:
            m = RandomForestRegressor(
                n_estimators=200,
                max_samples=sub,
                min_samples_leaf=leaf,
                criterion="squared_error",
                bootstrap=True,
                oob_score=True,
                random_state=random_state,
                n_jobs=-1,
            ).fit(X_tr, y_tr_s)
            coarse.append({
                "max_samples": sub,
                "min_samples_leaf": leaf,
                "OOB_RMSE": float(np.sqrt(mean_squared_error(y_tr_s, m.oob_prediction_))),
                "OOB_R2": float(m.oob_score_),
            })

    coarse_df = pd.DataFrame(coarse).sort_values("OOB_RMSE").reset_index(drop=True)
    b_sub = None if pd.isna(coarse_df.loc[0, "max_samples"]) else float(coarse_df.loc[0, "max_samples"])
    b_leaf = int(coarse_df.loc[0, "min_samples_leaf"])

    refine = []
    for criterion in ["squared_error", "absolute_error"]:
        for depth in [6, 7, 8, None]:
            n_est = 600 if criterion == "squared_error" else 300
            m = RandomForestRegressor(
                n_estimators=n_est,
                max_samples=b_sub,
                min_samples_leaf=b_leaf,
                max_depth=depth,
                criterion=criterion,
                bootstrap=True,
                oob_score=True,
                random_state=random_state,
                n_jobs=-1,
            ).fit(X_tr, y_tr_s)
            refine.append({
                "criterion": criterion,
                "max_depth": depth,
                "n_estimators": n_est,
                "OOB_RMSE": float(np.sqrt(mean_squared_error(y_tr_s, m.oob_prediction_))),
                "OOB_R2": float(m.oob_score_),
            })

    refine_df = pd.DataFrame(refine).sort_values("OOB_RMSE").reset_index(drop=True)
    return coarse_df, refine_df


def tune_other_models_cv(
    X_tr: np.ndarray,
    y_tr_s: np.ndarray,
    use_real_xgboost: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Runs 5-fold shuffled GridSearchCV strictly on the 80% training split
    for GBR, XGBR/HistGBR, KNN, and SVR.
    """
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = "neg_root_mean_squared_error"
    tuned = {}

    gs_gbr = GridSearchCV(
        GradientBoostingRegressor(random_state=random_state),
        {
            "n_estimators": [150, 200, 300],
            "max_depth": [3, 4, 5],
            "learning_rate": [0.03, 0.05, 0.1],
            "min_samples_leaf": [10, 20, 30],
            "subsample": [0.8, 1.0],
        },
        cv=cv, scoring=scoring, n_jobs=-1,
    ).fit(X_tr, y_tr_s)
    tuned["GBR"] = (gs_gbr.best_params_, -float(gs_gbr.best_score_), gs_gbr.best_estimator_)

    if use_real_xgboost:
        from xgboost import XGBRegressor
        xgb_est = XGBRegressor(tree_method="hist", objective="reg:squarederror", random_state=random_state, n_jobs=1)
        xgb_grid = {
            "n_estimators": [200, 300],
            "max_depth": [3, 4, 5],
            "learning_rate": [0.03, 0.05],
            "min_child_weight": [15, 30, 50],
            "subsample": [0.8],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
    else:
        xgb_est = HistGradientBoostingRegressor(random_state=random_state)
        xgb_grid = {
            "max_iter": [150, 200, 300],
            "max_leaf_nodes": [15, 31],
            "min_samples_leaf": [20, 30, 50],
            "learning_rate": [0.03, 0.05, 0.1],
            "l2_regularization": [0.5, 1.0, 2.0],
        }
    gs_xgb = GridSearchCV(xgb_est, xgb_grid, cv=cv, scoring=scoring, n_jobs=-1).fit(X_tr, y_tr_s)
    tuned["XGBR"] = (gs_xgb.best_params_, -float(gs_xgb.best_score_), gs_xgb.best_estimator_)

    gs_knn = GridSearchCV(
        make_pipeline(StandardScaler(), KNeighborsRegressor()),
        {
            "kneighborsregressor__n_neighbors": [15, 30, 40, 60, 80],
            "kneighborsregressor__weights": ["uniform", "distance"],
        },
        cv=cv, scoring=scoring, n_jobs=-1,
    ).fit(X_tr, y_tr_s)
    tuned["KNN"] = (gs_knn.best_params_, -float(gs_knn.best_score_), gs_knn.best_estimator_)

    gs_svr = GridSearchCV(
        TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf", cache_size=250)),
            transformer=StandardScaler(),
        ),
        {
            "regressor__svr__C": [1.0, 5.0, 10.0, 50.0],
            "regressor__svr__gamma": ["scale", 5.0, 10.0, 20.0],
            "regressor__svr__epsilon": [0.01, 0.1],
        },
        cv=cv, scoring=scoring, n_jobs=-1,
    ).fit(X_tr, y_tr_s)
    tuned["SVR"] = (gs_svr.best_params_, -float(gs_svr.best_score_), gs_svr.best_estimator_)

    return tuned


def run_table4_benchmark(data_dir: str = ".", use_real_xgboost: bool = False) -> pd.DataFrame:
    datasets = resolve_datasets(data_dir)
    rows = []
    for ds_name, fname in datasets:
        df = load_excel_first_sheet(fname)
        X = df[["Hcav"]].values
        clean_map = compute_clean_curves(X)

        for target_col, target_label in [("S_ID", "Id"), ("S_Vth", "Vth")]:
            y = df[target_col].values
            y_clean = clean_map[target_col]

            tr_i, te_i = train_test_split(np.arange(len(df)), test_size=0.20, random_state=42)
            X_tr, X_te = X[tr_i], X[te_i]
            y_tr, y_te = y[tr_i], y[te_i]

            sc = MinMaxScaler().fit(y_tr.reshape(-1, 1))
            y_tr_s = sc.transform(y_tr.reshape(-1, 1)).ravel()
            y_te_s = sc.transform(y_te.reshape(-1, 1)).ravel()
            y_cl_te_s = sc.transform(y_clean[te_i].reshape(-1, 1)).ravel()

            for mname, model in build_models(use_real_xgboost=use_real_xgboost).items():
                t0 = time.perf_counter()
                model.fit(X_tr, y_tr_s)
                dt = time.perf_counter() - t0

                p_te_s = model.predict(X_te)
                p_tr_s = model.predict(X_tr)
                p_te_phys = sc.inverse_transform(p_te_s.reshape(-1, 1)).ravel()
                p_tr_phys = sc.inverse_transform(p_tr_s.reshape(-1, 1)).ravel()

                mse = float(mean_squared_error(y_te_s, p_te_s))
                rows.append({
                    "Dataset": ds_name,
                    "Target": target_label,
                    "Algorithm": mname,
                    "Test_R2": float(r2_score(y_te_s, p_te_s)),
                    "Test_MSE": mse,
                    "Test_RMSE": float(np.sqrt(mse)),
                    "Test_MAE": float(mean_absolute_error(y_te_s, p_te_s)),
                    "Test_Acc": float((1.0 - mean_absolute_percentage_error(y_te, p_te_phys)) * 100.0),
                    "Train_R2": float(r2_score(y_tr_s, p_tr_s)),
                    "Train_Acc": float((1.0 - mean_absolute_percentage_error(y_tr, p_tr_phys)) * 100.0),
                    "Clean_R2": float(r2_score(y_cl_te_s, p_te_s)),
                    "Clean_RMSE": float(np.sqrt(mean_squared_error(y_cl_te_s, p_te_s))),
                    "Fit_Time": dt,
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df_t4 = run_table4_benchmark(data_dir=".", use_real_xgboost=False)
    df_t4.to_csv("table4_10pct_results.csv", index=False)

    ov = (
        df_t4.groupby("Algorithm")[
            ["Test_R2", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_Acc", "Train_Acc", "Clean_R2", "Clean_RMSE", "Fit_Time"]
        ]
        .mean()
        .sort_values("Test_R2", ascending=False)
    )
    ov["Gap_Acc"] = ov["Train_Acc"] - ov["Test_Acc"]
    print("=== TABLE 4 SUMMARY (10% Noise, 80/20 Hold-Out Split) ===")
    print(ov.to_string())

    # Set RUN_TUNING = True to execute full OOB + 5-fold GridSearchCV sweeps
    RUN_TUNING = False
    if RUN_TUNING:
        _, first_file = resolve_datasets(".")[0]
        df_c = load_excel_first_sheet(first_file)
        X_c = df_c[["Hcav"]].values
        for tcol in ["S_ID", "S_Vth"]:
            y_c = df_c[tcol].values
            X_tr, _, y_tr, _ = train_test_split(X_c, y_c, test_size=0.20, random_state=42)
            y_tr_s = MinMaxScaler().fit_transform(y_tr.reshape(-1, 1)).ravel()
            print(f"\n--- RFR OOB Tuning ({tcol}) ---")
            c_df, r_df = tune_rfr_oob(X_tr, y_tr_s)
            print(c_df.head(5).to_string(index=False))
            print(r_df.to_string(index=False))
            print(f"\n--- 5-Fold GridSearchCV ({tcol}) ---")
            for name, (params, rmse, _) in tune_other_models_cv(X_tr, y_tr_s).items():
                print(f"  {name:5s} | Best CV RMSE={rmse:.5f} | Params={params}")
