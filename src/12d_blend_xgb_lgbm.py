import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    SECOND_MODEL_NAME = "LightGBM"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier as LGBMClassifier
    SECOND_MODEL_NAME = "HistGB (sklearn)"

from config_features import EXTENDED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "reports" / "phase5_ensemble_blend.csv"
SEED = 42

# ---------- 1. Load data ----------
X_train = pd.read_parquet(P / "X_train.parquet")
F_train = pd.read_parquet(P / "F_train.parquet")
y_train = pd.read_parquet(P / "y_train.parquet")["is_fraud"]
meta_train = pd.read_parquet(P / "meta_train.parquet")
D_train = pd.concat([X_train.reset_index(drop=True), F_train.reset_index(drop=True)], axis=1)

info = json.loads((P / "split_info.json").read_text(encoding="utf-8"))
is_val = (meta_train["unix_time"] > info["val_start_unix_time"]).values

D_sub, D_val = D_train[~is_val].copy(), D_train[is_val].copy()
y_sub, y_val = y_train[~is_val].values, y_train[is_val].values

print(f"Sub-train {len(D_sub):,} | Validation {len(D_val):,}", flush=True)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


LOG_COLS = [
    "amt",
    "prev_mean_amt",
    "time_since_prev_h",
    "amt_ratio_to_prev_mean",
    "city_pop",
    "dist_km",
]


def prepare_enhanced(d):
    cols = [c for c in EXTENDED_FEATURES if c in d.columns]
    df = d[cols].copy()

    df["is_new_card"] = df["prev_mean_amt"].isnull().astype(int)
    df["amt_diff_from_prev_mean"] = df["amt"] - df["prev_mean_amt"].fillna(df["amt"])

    if "hour" in df.columns:
        df["is_night"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)

    if {"lat", "long", "merch_lat", "merch_long"}.issubset(df.columns):
        df["dist_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    for c in LOG_COLS:
        if c in df.columns:
            df[c] = np.log1p(np.maximum(df[c], 0))

    return df


sub_df = prepare_enhanced(D_sub)
val_df = prepare_enhanced(D_val)

cat = [c for c in ["category", "day_of_week", "gender", "state"] if c in sub_df.columns]
num = [c for c in sub_df.columns if c not in cat]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
])

Xs = pre.fit_transform(sub_df)
Xv = pre.transform(val_df)
print(f"Matrix shape: {Xs.shape} | Second model: {SECOND_MODEL_NAME}", flush=True)


def evaluate(y, proba):
    p, r, th = precision_recall_curve(y, proba)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1s))
    pred = (proba >= 0.5).astype(int)
    return {
        "PR-AUC": round(float(average_precision_score(y, proba)), 4),
        "ROC-AUC": round(float(roc_auc_score(y, proba)), 4),
        "P@0.5": round(float(precision_score(y, pred, zero_division=0)), 4),
        "R@0.5": round(float(recall_score(y, pred)), 4),
        "best_thr": round(float(th[i]), 4),
        "P@best": round(float(p[i]), 4),
        "R@best": round(float(r[i]), 4),
        "F1@best": round(float(f1s[i]), 4),
    }


# ---------- 2. Train XGBoost ----------
t0 = time.time()
xgb = XGBClassifier(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.85,
    colsample_bytree=0.8,
    scale_pos_weight=3.0,
    tree_method="hist",
    n_jobs=-1,
    random_state=SEED,
    eval_metric="aucpr",
)
xgb.fit(Xs, y_sub)
proba_xgb = xgb.predict_proba(Xv)[:, 1]
print(f"XGBoost trained in {time.time() - t0:.1f}s", flush=True)

# ---------- 3. Train LightGBM (or HistGB fallback) ----------
t0 = time.time()
if SECOND_MODEL_NAME == "LightGBM":
    lgbm = LGBMClassifier(
        n_estimators=700,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=200000,
        subsample=0.85,
        colsample_bytree=0.8,
        scale_pos_weight=3.0,
        n_jobs=-1,
        random_state=SEED,
        verbose=-1,
    )
else:
    lgbm = LGBMClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=63,
        random_state=SEED,
    )

lgbm.fit(Xs, y_sub)
proba_lgbm = lgbm.predict_proba(Xv)[:, 1]
print(f"{SECOND_MODEL_NAME} trained in {time.time() - t0:.1f}s", flush=True)

# ---------- 4. Evaluate single models & weighted blends ----------
rows = []
for w_xgb in [1.0, 0.8, 0.7, 0.6, 0.5, 0.3, 0.0]:
    w_lgb = round(1.0 - w_xgb, 2)
    label = (
        "XGBoost_only"
        if w_xgb == 1.0
        else f"{SECOND_MODEL_NAME}_only"
        if w_xgb == 0.0
        else f"Blend_{int(w_xgb*100)}XGB_{int(w_lgb*100)}LGB"
    )
    proba_blend = w_xgb * proba_xgb + w_lgb * proba_lgbm
    rows.append({"model": label, **evaluate(y_val, proba_blend)})

table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
table.to_csv(OUT, index=False)

pd.set_option("display.width", 250)
print("\n" + "=" * 75)
print("ENSEMBLE BLENDING RESULTS ON VALIDATION (sorted by PR-AUC)")
print("=" * 75)
print(table.to_string(index=False))
print(f"\nSaved: {OUT}")