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


# ---------- Step 3: distance ----------
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def distance_feature(X):
    return haversine_km(X["lat"], X["long"], X["merch_lat"], X["merch_long"])


# ---------- Step 4: behavior per card (PAST ONLY) ----------
def behavior_features(X, meta, history=None):
    """history = earlier data (Train) used only as past context for Test."""
    cur = pd.DataFrame({"cc_num": meta["cc_num"].values,
                        "amt": X["amt"].values,
                        "t": meta["unix_time"].values,
                        "is_current": 1})
    if history is not None:
        h = pd.DataFrame({"cc_num": history[0]["cc_num"].values,
                          "amt": history[1]["amt"].values,
                          "t": history[0]["unix_time"].values,
                          "is_current": 0})
        allrows = pd.concat([h, cur], ignore_index=True)
    else:
        allrows = cur
    allrows = allrows.sort_values(["cc_num", "t"], kind="stable").reset_index(drop=True)
    g = allrows.groupby("cc_num")["amt"]
    # shift(1) excludes the current row, so only earlier transactions are used
    allrows["prev_count"] = g.cumcount()
    allrows["prev_mean_amt"] = g.transform(lambda s: s.shift(1).expanding().mean())
    allrows["time_since_prev_h"] = allrows.groupby("cc_num")["t"].diff() / 3600
    out = allrows[allrows["is_current"] == 1].copy()
    out["amt_ratio_to_prev_mean"] = out["amt"] / out["prev_mean_amt"]
    return out


def rate_table(feature, y, bins, name):
    groups = pd.cut(feature, bins=bins)
    t = y.groupby(groups, observed=True).agg(["count", "mean"])
    t.columns = ["transactions", "fraud_rate_%"]
    t["fraud_rate_%"] = (t["fraud_rate_%"] * 100).round(3)
    print(f"\n--- Fraud rate by {name} ---")
    print(t.to_string())


print("=" * 60)
print("STEP 3: DISTANCE (not saved yet)")
print("=" * 60)
d_train, d_test = distance_feature(X_train), distance_feature(X_test)
print(f"Missing: {int(d_train.isnull().sum())} / {int(d_test.isnull().sum())}")
bins_d = [0, 25, 50, 75, 100, 125, 200]
rate_table(d_train, y_train, bins_d, "distance km (TRAIN)")
rate_table(d_test, y_test, bins_d, "distance km (TEST)")
print(f"\nCorrelation distance vs is_fraud: TRAIN = {d_train.corr(y_train):.4f} | "
      f"TEST = {d_test.corr(y_test):.4f}")

print("\n" + "=" * 60)
print("STEP 4: PER-CARD BEHAVIOR, past only (not saved yet)")
print("=" * 60)
b_train = behavior_features(X_train, meta_train)
b_test = behavior_features(X_test, meta_test, history=(meta_train, X_train))
b_train.index = range(len(b_train)); b_test.index = range(len(b_test))

# Re-align to original row order for target comparison
order_train = pd.Series(meta_train["cc_num"].values).to_frame("cc_num")
order_train["t"] = meta_train["unix_time"].values
order_train["row"] = np.arange(len(order_train))

for name, b, n in [("TRAIN", b_train, len(X_train)), ("TEST", b_test, len(X_test))]:
    print(f"\n{name}: rows = {len(b):,} (expected {n:,}) | "
          f"first-ever transactions of a card (no past) = {int(b['prev_mean_amt'].isnull().sum()):,}")

# Leakage self-test: a feature must not change if FUTURE rows are removed
sample_cards = meta_train["cc_num"].drop_duplicates().head(5)
mask = meta_train["cc_num"].isin(sample_cards).values
Xs, ms = X_train[mask].reset_index(drop=True), meta_train[mask].reset_index(drop=True)
full = behavior_features(Xs, ms).sort_values(["cc_num", "t"]).reset_index(drop=True)
cut = ms["unix_time"].quantile(0.5)
keep = (ms["unix_time"] <= cut).values
part = behavior_features(Xs[keep].reset_index(drop=True), ms[keep].reset_index(drop=True))
part = part.sort_values(["cc_num", "t"]).reset_index(drop=True)
same = full[full["t"] <= cut].reset_index(drop=True)
ok = np.allclose(same["prev_mean_amt"].fillna(-1), part["prev_mean_amt"].fillna(-1))
print(f"\nLEAKAGE TEST (feature unchanged when future rows are removed): {ok}")
print("Fraud rate by 'amt vs card's past mean' is checked next step, after sorting back to row order.")