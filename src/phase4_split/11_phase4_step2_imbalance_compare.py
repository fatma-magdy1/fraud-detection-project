import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config_features import CORE_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"
RATIO = 0.1          # target minority/majority ratio for undersampling and SMOTE
SEED = 42

# ---------- 1. Load and rebuild the same split as Step 1 ----------
X_train = pd.read_parquet(P / "X_train.parquet")
F_train = pd.read_parquet(P / "F_train.parquet")
y_train = pd.read_parquet(P / "y_train.parquet")["is_fraud"]
meta_train = pd.read_parquet(P / "meta_train.parquet")
D_train = pd.concat([X_train.reset_index(drop=True), F_train.reset_index(drop=True)], axis=1)

info = json.loads((P / "split_info.json").read_text(encoding="utf-8"))
is_val = (meta_train["unix_time"] > info["val_start_unix_time"]).values
sub, val = D_train[~is_val][CORE_FEATURES].copy(), D_train[is_val][CORE_FEATURES].copy()
y_sub, y_val = y_train[~is_val].values, y_train[is_val].values
print(f"Sub-train: {len(sub):,} rows ({int(y_sub.sum()):,} frauds) | "
      f"Validation: {len(val):,} rows ({int(y_val.sum()):,} frauds)")


# ---------- 2. Stateless transforms (no learning from data) ----------
def prepare(d):
    d = d.copy()
    d["is_new_card"] = d["prev_mean_amt"].isnull().astype(int)
    for c in ["amt", "prev_mean_amt", "time_since_prev_h", "amt_ratio_to_prev_mean"]:
        d[c] = np.log1p(d[c])
    return d


sub, val = prepare(sub), prepare(val)
NUM = ["amt", "hour", "is_night", "prev_mean_amt", "time_since_prev_h",
       "amt_ratio_to_prev_mean", "is_new_card"]
CAT = ["category", "day_of_week"]

# ---------- 3. Preprocessor: fitted on SUB-TRAIN only ----------
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
])
Xs = pre.fit_transform(sub)
Xv = pre.transform(val)
print(f"Prepared matrices: sub-train {Xs.shape} | validation {Xv.shape}")


# ---------- 4. Evaluation ----------
def evaluate(name, proba, seconds):
    pr_auc = average_precision_score(y_val, proba)
    roc = roc_auc_score(y_val, proba)
    pred = (proba >= 0.5).astype(int)
    p, r, th = precision_recall_curve(y_val, proba)
    f1s = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1s))
    return {"setting": name,
            "PR-AUC": round(pr_auc, 4), "ROC-AUC": round(roc, 4),
            "P@0.5": round(precision_score(y_val, pred, zero_division=0), 4),
            "R@0.5": round(recall_score(y_val, pred), 4),
            "F1@0.5": round(f1_score(y_val, pred, zero_division=0), 4),
            "best_thr": round(float(th[i]), 4),
            "P@best": round(float(p[i]), 4), "R@best": round(float(r[i]), 4),
            "F1@best": round(float(f1s[i]), 4), "sec": round(seconds, 1)}


def fit_predict(X, y, class_weight=None):
    t0 = time.time()
    model = LogisticRegression(max_iter=1000, class_weight=class_weight)
    model.fit(X, y)
    return model.predict_proba(Xv)[:, 1], time.time() - t0


# ---------- 5. Four settings (resampling touches SUB-TRAIN only) ----------
results = []

proba, sec = fit_predict(Xs, y_sub)
results.append(evaluate("1. No handling", proba, sec))

proba, sec = fit_predict(Xs, y_sub, class_weight="balanced")
results.append(evaluate("2. Class weight", proba, sec))

Xu, yu = RandomUnderSampler(sampling_strategy=RATIO, random_state=SEED).fit_resample(Xs, y_sub)
print(f"Undersampled train: {Xu.shape[0]:,} rows ({int(yu.sum()):,} frauds)")
proba, sec = fit_predict(Xu, yu)
results.append(evaluate("3. Undersampling", proba, sec))

Xo, yo = SMOTE(sampling_strategy=RATIO, random_state=SEED).fit_resample(Xs, y_sub)
print(f"SMOTE train: {Xo.shape[0]:,} rows ({int(yo.sum()):,} frauds)")
proba, sec = fit_predict(Xo, yo)
results.append(evaluate("4. SMOTE", proba, sec))

# ---------- 6. Report ----------
table = pd.DataFrame(results).set_index("setting")
pd.set_option("display.width", 250)
print("\n" + "=" * 60)
print("VALIDATION RESULTS (Logistic Regression, CORE features)")
print("=" * 60)
print(table.to_string())
print(f"\nBaseline PR-AUC of a random model = fraud rate = {y_val.mean():.4f}")
print(f"Accuracy of 'always legitimate' on validation = {(1 - y_val.mean()) * 100:.2f}%")
table.to_csv(PROJECT_ROOT / "reports" / "phase4_step2_imbalance_compare.csv")
print("Saved: reports/phase4_step2_imbalance_compare.csv")