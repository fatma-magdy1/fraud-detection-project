from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
y_train = pd.read_parquet(PROCESSED_DIR / "y_train.parquet")["is_fraud"]
meta_train = pd.read_parquet(PROCESSED_DIR / "meta_train.parquet")
X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
y_test = pd.read_parquet(PROCESSED_DIR / "y_test.parquet")["is_fraud"]
meta_test = pd.read_parquet(PROCESSED_DIR / "meta_test.parquet")


# ---------- Feature functions (same code for Train and Test) ----------
def time_age_distance(X):
    t = X["trans_date_trans_time"]
    out = pd.DataFrame(index=X.index)
    out["hour"] = t.dt.hour
    out["day_of_week"] = t.dt.day_of_week
    out["month"] = t.dt.month
    out["is_night"] = ((t.dt.hour >= 22) | (t.dt.hour <= 3)).astype(int)
    out["age"] = (t - X["dob"]).dt.days / 365.25
    r = 6371.0
    p1, p2 = np.radians(X["lat"]), np.radians(X["merch_lat"])
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(X["merch_long"] - X["long"]) / 2) ** 2)
    out["distance_km"] = 2 * r * np.arcsin(np.sqrt(a))
    return out


def behavior_features(X, meta, history=None):
    """Per-card features using ONLY earlier transactions.
    history = (X_hist, meta_hist) of an earlier period (Train), used as past context for Test."""
    cur = pd.DataFrame({"row": np.arange(len(X)), "cc_num": meta["cc_num"].values,
                        "amt": X["amt"].values, "t": meta["unix_time"].values, "is_current": 1})
    if history is not None:
        Xh, mh = history
        h = pd.DataFrame({"row": -1, "cc_num": mh["cc_num"].values,
                          "amt": Xh["amt"].values, "t": mh["unix_time"].values, "is_current": 0})
        allrows = pd.concat([h, cur], ignore_index=True)
    else:
        allrows = cur
    allrows = allrows.sort_values(["cc_num", "t"], kind="stable").reset_index(drop=True)
    g = allrows.groupby("cc_num")
    allrows["prev_count"] = g.cumcount()
    prev_sum = g["amt"].cumsum() - allrows["amt"]          # sum of EARLIER amounts only
    allrows["prev_mean_amt"] = prev_sum / allrows["prev_count"].replace(0, np.nan)
    allrows["time_since_prev_h"] = g["t"].diff() / 3600
    allrows["amt_ratio_to_prev_mean"] = allrows["amt"] / allrows["prev_mean_amt"]
    out = allrows[allrows["is_current"] == 1].sort_values("row").set_index("row")
    out.index.name = None
    return out[["prev_count", "prev_mean_amt", "time_since_prev_h", "amt_ratio_to_prev_mean"]]


def build(X, meta, history=None):
    return pd.concat([time_age_distance(X), behavior_features(X, meta, history)], axis=1)


F_train = build(X_train, meta_train)
F_test = build(X_test, meta_test, history=(X_train, meta_train))

print("=" * 60)
print("PHASE 3 - STEP 5: BEHAVIOR SIGNAL, LEAKAGE TEST, SAVE")
print("=" * 60)
print(f"F_train: {F_train.shape} | F_test: {F_test.shape}")
print(f"Rows align with X: {len(F_train) == len(X_train)} / {len(F_test) == len(X_test)}")
print("\nMissing values per feature (TRAIN / TEST):")
print(pd.DataFrame({"train": F_train.isnull().sum(), "test": F_test.isnull().sum()}).to_string())


# ---------- Signal check (descriptive) ----------
def rate_table(feature, y, bins, label):
    groups = pd.cut(feature, bins=bins, include_lowest=True)
    t = y.groupby(groups, observed=True).agg(["count", "mean"])
    t.columns = ["transactions", "fraud_rate_%"]
    t["fraud_rate_%"] = (t["fraud_rate_%"] * 100).round(3)
    print(f"\n--- Fraud rate by {label} ---")
    print(t.to_string())


for name, F, y in [("TRAIN", F_train, y_train), ("TEST", F_test, y_test)]:
    rate_table(F["amt_ratio_to_prev_mean"].dropna(), y[F["amt_ratio_to_prev_mean"].notna()],
               [0, 0.5, 1, 2, 4, 8, np.inf], f"amt / card's past mean ({name})")
    rate_table(F["time_since_prev_h"].dropna(), y[F["time_since_prev_h"].notna()],
               [0, 1, 6, 24, 72, np.inf], f"hours since card's previous transaction ({name})")
    rate_table(F["prev_count"], y, [0, 10, 100, 500, 1000, np.inf],
               f"number of card's previous transactions ({name})")

# ---------- Leakage self-test on all 3 behavior features ----------
cards = meta_train["cc_num"].drop_duplicates().head(5)
mask = meta_train["cc_num"].isin(cards).values
Xs, ms = X_train[mask].reset_index(drop=True), meta_train[mask].reset_index(drop=True)
full = behavior_features(Xs, ms)
keep = (ms["unix_time"] <= ms["unix_time"].quantile(0.5)).values   # past half only
part = behavior_features(Xs[keep].reset_index(drop=True), ms[keep].reset_index(drop=True))
print("\n--- LEAKAGE TEST: feature must not change when future rows are removed ---")
for col in full.columns:
    same = np.allclose(full[col].values[keep], part[col].values, equal_nan=True)
    print(f"{col:<26}: {same}")

# ---------- Save ----------
F_train.to_parquet(PROCESSED_DIR / "F_train.parquet", index=False)
F_test.to_parquet(PROCESSED_DIR / "F_test.parquet", index=False)
for name, F in [("train", F_train), ("test", F_test)]:
    back = pd.read_parquet(PROCESSED_DIR / f"F_{name}.parquet")
    print(f"\nF_{name} reloaded: {back.shape} | identical to memory: {F.reset_index(drop=True).equals(back)}")
print(f"Columns saved: {list(F_train.columns)}")
print("Not recommended (weak/unstable signal, decide by experiment): distance_km, month")