from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config_features import EXTENDED_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_ensemble_pipeline.joblib"
OUT_DIR = PROJECT_ROOT / "dashboard_data"
OUT_DIR.mkdir(exist_ok=True)

LOG_COLS = ["amt", "prev_mean_amt", "time_since_prev_h",
            "amt_ratio_to_prev_mean", "city_pop", "dist_km"]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def prepare_enhanced(d):
    cols = [c for c in EXTENDED_FEATURES if c in d.columns]
    df = d[cols].copy()
    df["is_new_card"] = df["prev_mean_amt"].isnull().astype(int)
    df["amt_diff_from_prev_mean"] = df["amt"] - df["prev_mean_amt"].fillna(df["amt"])
    df["is_night"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)
    df["dist_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    for c in LOG_COLS:
        if c in df.columns:
            df[c] = np.log1p(np.maximum(df[c], 0))
    return df


# ---------- 1. Load ----------
art = joblib.load(MODEL_PATH)
X_test = pd.read_parquet(P / "X_test.parquet")
F_test = pd.read_parquet(P / "F_test.parquet")
y_test = pd.read_parquet(P / "y_test.parquet")["is_fraud"].values
meta_test = pd.read_parquet(P / "meta_test.parquet")
D_test = pd.concat([X_test.reset_index(drop=True), F_test.reset_index(drop=True)], axis=1)
print(f"Test rows: {len(D_test):,}", flush=True)

# ---------- 2. Predict (same recipe as 13_phase6_final_test.py) ----------
df = prepare_enhanced(D_test)
Xm = art["preprocessor"].transform(df)
w = art["weights"]
p_xgb = art["xgb_model"].predict_proba(Xm)[:, 1]
p_hgb = art["hgb_model"].predict_proba(Xm)[:, 1]
proba = w["xgb"] * p_xgb + w["hist_gb"] * p_hgb
thr = art["threshold"]
pred = (proba >= thr).astype(int)

# ---------- 3. Verification against Phase 6 ----------
tp = int(((pred == 1) & (y_test == 1)).sum())
fp = int(((pred == 1) & (y_test == 0)).sum())
fn = int(((pred == 0) & (y_test == 1)).sum())
tn = int(((pred == 0) & (y_test == 0)).sum())
print("\n--- Verification (Phase 6 reported TP=1772, FP=265, FN=373, TN=553309) ---")
print(f"TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")
print(f"Matches Phase 6: {(tp, fp, fn, tn) == (1772, 265, 373, 553309)}")
print(f"Threshold used: {thr}")

# ---------- 4. Build dashboard table ----------
out = pd.DataFrame({
    "trans_time": D_test["trans_date_trans_time"].values,
    "unix_time": meta_test["unix_time"].values,
    "card_id": meta_test["cc_num"].astype(str).str[-4:].values,   # last 4 digits only
    "merchant": X_test["merchant"].values,
    "category": D_test["category"].values,
    "amt": D_test["amt"].values,
    "state": D_test["state"].values,
    "hour": D_test["hour"].values,
    "amt_ratio_to_prev_mean": D_test["amt_ratio_to_prev_mean"].values,
    "dist_km": haversine_km(D_test["lat"], D_test["long"], D_test["merch_lat"], D_test["merch_long"]).values,
    "proba": proba,
    "risk_score": np.round(proba * 100).astype(int),
    "predicted_fraud": pred,
    "actual_fraud": y_test,
})
out["outcome"] = np.select(
    [(pred == 1) & (y_test == 1), (pred == 1) & (y_test == 0),
     (pred == 0) & (y_test == 1)],
    ["TP", "FP", "FN"], default="TN")
out["txn_id"] = ["TXN-" + str(i + 1).zfill(6) for i in range(len(out))]

out.to_parquet(OUT_DIR / "dashboard_test.parquet", index=False)
print(f"\nSaved: {OUT_DIR / 'dashboard_test.parquet'}  shape={out.shape}")
print("\nTop 5 by risk:")
print(out.sort_values("proba", ascending=False)[
    ["txn_id", "category", "amt", "hour", "risk_score", "actual_fraud", "outcome"]].head().to_string(index=False))
print("\nRisk score bands (count):")
print(pd.cut(out["risk_score"], [-1, 20, 40, 60, 80, 100]).value_counts().sort_index().to_string())