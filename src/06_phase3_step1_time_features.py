from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
y_train = pd.read_parquet(PROCESSED_DIR / "y_train.parquet")["is_fraud"]
X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
y_test = pd.read_parquet(PROCESSED_DIR / "y_test.parquet")["is_fraud"]


def time_features(X):
    t = X["trans_date_trans_time"]
    out = pd.DataFrame(index=X.index)
    out["hour"] = t.dt.hour
    out["day_of_week"] = t.dt.dayofweek      # 0 = Monday
    out["month"] = t.dt.month
    out["is_night"] = ((t.dt.hour >= 22) | (t.dt.hour <= 3)).astype(int)
    return out


tf_train = time_features(X_train)
tf_test = time_features(X_test)

print("=" * 60)
print("PHASE 3 - STEP 1: TIME FEATURES (not saved yet)")
print("=" * 60)
print(f"Train shape: {tf_train.shape} | Test shape: {tf_test.shape}")
print(f"Missing values: {int(tf_train.isnull().sum().sum())} / {int(tf_test.isnull().sum().sum())}")

# Descriptive signal check on TRAIN only
for col in ["hour", "day_of_week", "month", "is_night"]:
    rate = (y_train.groupby(tf_train[col]).agg(["count", "mean"]))
    rate.columns = ["transactions", "fraud_rate_%"]
    rate["fraud_rate_%"] = (rate["fraud_rate_%"] * 100).round(3)
    print(f"\n--- Fraud rate by {col} (TRAIN) ---")
    print(rate.to_string())

print("\n--- is_night fraud rate in TEST (for comparison) ---")
night_test = (y_test.groupby(tf_test["is_night"]).mean() * 100).round(3)
print(night_test.to_string())