import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config_features import CORE_FEATURES, EXTENDED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "reports" / "phase5_results_extended.csv"
RATIO = 0.1
SEED = 42
FEATURE_SETS = ["extended"]      # Core was already run; this run compares Extended

# ---------- 1. Load and rebuild the split ----------
X_train = pd.read_parquet(P / "X_train.parquet")
F_train = pd.read_parquet(P / "F_train.parquet")
y_train = pd.read_parquet(P / "y_train.parquet")["is_fraud"]
meta_train = pd.read_parquet(P / "meta_train.parquet")
D_train = pd.concat([X_train.reset_index(drop=True), F_train.reset_index(drop=True)], axis=1)

info = json.loads((P / "split_info.json").read_text(encoding="utf-8"))
is_val = (meta_train["unix_time"] > info["val_start_unix_time"]).values
D_sub, D_val = D_train[~is_val], D_train[is_val]
y_sub, y_val = y_train[~is_val].values, y_train[is_val].values
SPW = float((y_sub == 0).sum() / (y_sub == 1).sum())
print(f"Sub-train {len(D_sub):,} | Validation {len(D_val):,} | scale_pos_weight = {SPW:.1f}", flush=True)

LOG_COLS = ["amt", "prev_mean_amt", "time_since_prev_h", "amt_ratio_to_prev_mean", "city_pop"]


def prepare(d, features):
    d = d[features].copy()
    d["is_new_card"] = d["prev_mean_amt"].isnull().astype(int)
    for c in LOG_COLS:
        if c in d.columns:
            d[c] = np.log1p(d[c])
    return d


def build_matrices(features):
    sub, val = prepare(D_sub, features), prepare(D_val, features)
    cat = [c for c in ["category", "day_of_week", "gender", "state"] if c in features]
    num = [c for c in sub.columns if c not in cat]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    Xs = pre.fit_transform(sub)          # learned from SUB-TRAIN only
    Xv = pre.transform(val)
    return Xs, Xv


def make_model(name, weighted):
    if name == "LogReg":
        return LogisticRegression(max_iter=1000, class_weight="balanced" if weighted else None)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5,
                                      n_jobs=-1, random_state=SEED,
                                      class_weight="balanced_subsample" if weighted else None)
    return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, tree_method="hist",
                         n_jobs=-1, random_state=SEED, eval_metric="aucpr",
                         scale_pos_weight=SPW if weighted else 1.0)


def evaluate(y, proba):
    p, r, th = precision_recall_curve(y, proba)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1s))
    pred = (proba >= 0.5).astype(int)
    return {"PR-AUC": round(average_precision_score(y, proba), 4),
            "ROC-AUC": round(roc_auc_score(y, proba), 4),
            "P@0.5": round(precision_score(y, pred, zero_division=0), 4),
            "R@0.5": round(recall_score(y, pred), 4),
            "best_thr": round(float(th[i]), 4),
            "P@best": round(float(p[i]), 4), "R@best": round(float(r[i]), 4),
            "F1@best": round(float(f1s[i]), 4)}


# ---------- 2. Run all experiments ----------
rows = []
for fs in FEATURE_SETS:
    features = CORE_FEATURES if fs == "core" else EXTENDED_FEATURES
    Xs, Xv = build_matrices(features)
    print(f"\n=== Feature set: {fs} | matrix {Xs.shape} ===", flush=True)

    # Undersampling touches the prepared SUB-TRAIN only
    Xu, yu = RandomUnderSampler(sampling_strategy=RATIO, random_state=SEED).fit_resample(Xs, y_sub)

    for model_name in ["LogReg", "RandomForest", "XGBoost"]:
        for setting, (Xtr, ytr, weighted) in {
            "none": (Xs, y_sub, False),
            "class_weight": (Xs, y_sub, True),
            "undersample": (Xu, yu, False),
        }.items():
            t0 = time.time()
            model = make_model(model_name, weighted)
            model.fit(Xtr, ytr)
            proba = model.predict_proba(Xv)[:, 1]
            res = {"features": fs, "model": model_name, "setting": setting,
                   **evaluate(y_val, proba), "sec": round(time.time() - t0, 1)}
            rows.append(res)
            print(f"{fs:<8}{model_name:<13}{setting:<13} PR-AUC={res['PR-AUC']:.4f} "
                  f"F1@best={res['F1@best']:.4f} ({res['sec']}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)     # save after every run

# ---------- 3. Final table ----------
table = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
pd.set_option("display.width", 250)
print("\n" + "=" * 60)
print("ALL RESULTS ON VALIDATION (sorted by PR-AUC)")
print("=" * 60)
print(table.to_string(index=False))
print(f"\nRandom-model PR-AUC baseline = {y_val.mean():.4f}")
print(f"Saved: {OUT}")