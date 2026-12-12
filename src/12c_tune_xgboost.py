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

from config_features import EXTENDED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "reports" / "phase5_xgb_tuning.csv"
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

    # 1. Existing missing indicator
    df["is_new_card"] = df["prev_mean_amt"].isnull().astype(int)

    # 2. Extra zero-leakage features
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
print(f"Enhanced Extended Matrix shape: {Xs.shape}", flush=True)


def evaluate(y, proba):
    p, r, th = precision_recall_curve(y, proba)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1s))
    pred = (proba >= 0.5).astype(int)
    return {
        "PR-AUC": round(average_precision_score(y, proba), 4),
        "ROC-AUC": round(roc_auc_score(y, proba), 4),
        "P@0.5": round(precision_score(y, pred, zero_division=0), 4),
        "R@0.5": round(recall_score(y, pred), 4),
        "best_thr": round(float(th[i]), 4),
        "P@best": round(float(p[i]), 4),
        "R@best": round(float(r[i]), 4),
        "F1@best": round(float(f1s[i]), 4),
    }


configs = [
    {
        "config": "1_baseline_plus_features",
        "n_estimators": 300,
        "learning_rate": 0.1,
        "max_depth": 6,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "scale_pos_weight": 1.0,
    },
    {
        "config": "2_deeper_d7_lr007",
        "n_estimators": 500,
        "learning_rate": 0.07,
        "max_depth": 7,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": 1.0,
    },
    {
        "config": "3_deeper_d8_lr005",
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 8,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 1.0,
    },
    {
        "config": "4_d8_lr005_spw3",
        "n_estimators": 600,
        "learning_rate": 0.05,
        "max_depth": 8,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 3.0,
    },
]

rows = []
for cfg in configs:
    t0 = time.time()
    name = cfg["config"]
    model = XGBClassifier(
        n_estimators=cfg["n_estimators"],
        learning_rate=cfg["learning_rate"],
        max_depth=cfg["max_depth"],
        subsample=cfg["subsample"],
        colsample_bytree=cfg["colsample_bytree"],
        scale_pos_weight=cfg["scale_pos_weight"],
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        eval_metric="aucpr",
    )
    model.fit(Xs, y_sub)
    proba = model.predict_proba(Xv)[:, 1]
    res = {"config": name, **evaluate(y_val, proba), "sec": round(time.time() - t0, 1)}
    rows.append(res)
    print(
        f"{name:<26} PR-AUC={res['PR-AUC']:.4f} | P@best={res['P@best']:.4f} "
        f"R@best={res['R@best']:.4f} F1@best={res['F1@best']:.4f} ({res['sec']}s)",
        flush=True,
    )
    pd.DataFrame(rows).to_csv(OUT, index=False)

table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
pd.set_option("display.width", 250)
print("\n" + "=" * 75)
print("XGBOOST TUNING + EXTRA FEATURES ON VALIDATION")
print("=" * 75)
print(table.to_string(index=False))
print(f"\nSaved: {OUT}")