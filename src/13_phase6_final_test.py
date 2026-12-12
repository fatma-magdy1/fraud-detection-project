import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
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
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
FIXED_THRESHOLD = 0.3265  # Locked from Validation (Blend_70XGB_30HistGB)
W_XGB = 0.70
W_HGB = 0.30

# ---------- 1. Load full Train and Test ----------
X_train = pd.read_parquet(P / "X_train.parquet")
F_train = pd.read_parquet(P / "F_train.parquet")
y_train = pd.read_parquet(P / "y_train.parquet")["is_fraud"].values

X_test = pd.read_parquet(P / "X_test.parquet")
F_test = pd.read_parquet(P / "F_test.parquet")
y_test = pd.read_parquet(P / "y_test.parquet")["is_fraud"].values

D_train = pd.concat([X_train.reset_index(drop=True), F_train.reset_index(drop=True)], axis=1)
D_test = pd.concat([X_test.reset_index(drop=True), F_test.reset_index(drop=True)], axis=1)

print(f"Full Train: {len(D_train):,} rows | Test: {len(D_test):,} rows", flush=True)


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


train_df = prepare_enhanced(D_train)
test_df = prepare_enhanced(D_test)

cat = [c for c in ["category", "day_of_week", "gender", "state"] if c in train_df.columns]
num = [c for c in train_df.columns if c not in cat]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
])

X_tr_mat = pre.fit_transform(train_df)
X_te_mat = pre.transform(test_df)

# ---------- 2. Train winning Ensemble (70% XGBoost + 30% HistGradientBoosting) ----------
print("Training XGBoost (70%) on Full Train...", flush=True)
xgb_model = XGBClassifier(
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
xgb_model.fit(X_tr_mat, y_train)

print("Training HistGradientBoosting (30%) on Full Train...", flush=True)
hgb_model = HistGradientBoostingClassifier(
    max_iter=500,
    learning_rate=0.05,
    max_leaf_nodes=63,
    random_state=SEED,
)
hgb_model.fit(X_tr_mat, y_train)

# ---------- 3. Evaluate ONCE on Test ----------
proba_xgb = xgb_model.predict_proba(X_te_mat)[:, 1]
proba_hgb = hgb_model.predict_proba(X_te_mat)[:, 1]
proba_test = W_XGB * proba_xgb + W_HGB * proba_hgb
pred_test = (proba_test >= FIXED_THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()

metrics = {
    "model": "Blend_70XGB_30HistGB",
    "weights": {"xgb": W_XGB, "hist_gb": W_HGB},
    "threshold_from_val": FIXED_THRESHOLD,
    "PR-AUC": round(float(average_precision_score(y_test, proba_test)), 4),
    "ROC-AUC": round(float(roc_auc_score(y_test, proba_test)), 4),
    "Accuracy": round(float(accuracy_score(y_test, pred_test)), 4),
    "Precision": round(float(precision_score(y_test, pred_test, zero_division=0)), 4),
    "Recall": round(float(recall_score(y_test, pred_test)), 4),
    "F1-Score": round(float(f1_score(y_test, pred_test)), 4),
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
}

print("\n" + "=" * 68)
print("FINAL TEST SET RESULTS - ENSEMBLE (70% XGBoost + 30% HistGB)")
print("=" * 68)
for k, v in metrics.items():
    if k not in {"TN", "FP", "FN", "TP", "weights"}:
        print(f"{k:<22}: {v}")

print("\n--- Confusion Matrix on Test ---")
print(f"True Negatives  (TN - سليم وتوقعه سليم)       : {tn:,}")
print(f"False Positives (FP - سليم وتوقعه احتيال خطأ) : {fp:,}")
print(f"False Negatives (FN - احتيال وفاته الموديل)    : {fn:,}")
print(f"True Positives  (TP - احتيال ومسكه الموديل)   : {tp:,}")

# Save report & ensemble artifact for Phase 7 (Streamlit)
(REPORTS_DIR / "phase6_final_test_metrics.json").write_text(
    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
)

artifact = {
    "preprocessor": pre,
    "xgb_model": xgb_model,
    "hgb_model": hgb_model,
    "weights": {"xgb": W_XGB, "hist_gb": W_HGB},
    "threshold": FIXED_THRESHOLD,
    "raw_features": [c for c in EXTENDED_FEATURES if c in D_train.columns],
    "cat_cols": cat,
    "num_cols": num,
}
model_path = MODELS_DIR / "fraud_ensemble_pipeline.joblib"
joblib.dump(artifact, model_path)

print(f"\nSaved final metrics  : {REPORTS_DIR / 'phase6_final_test_metrics.json'}")
print(f"Saved ensemble bundle: {model_path}")