from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
y_train = pd.read_parquet(PROCESSED_DIR / "y_train.parquet")["is_fraud"]
X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
y_test = pd.read_parquet(PROCESSED_DIR / "y_test.parquet")["is_fraud"]

BINS = [0, 18, 25, 35, 45, 55, 65, 75, 120]


def age_feature(X):
    delta_days = (X["trans_date_trans_time"] - X["dob"]).dt.days
    return delta_days / 365.25


age_train = age_feature(X_train)
age_test = age_feature(X_test)

print("=" * 60)
print("PHASE 3 - STEP 2: AGE (not saved yet)")
print("=" * 60)
for name, a in [("TRAIN", age_train), ("TEST", age_test)]:
    print(f"\n{name}: missing = {int(a.isnull().sum())} | min = {a.min():.1f} | "
          f"median = {a.median():.1f} | max = {a.max():.1f}")

for name, a, y in [("TRAIN", age_train, y_train), ("TEST", age_test, y_test)]:
    groups = pd.cut(a, bins=BINS, right=False)
    table = y.groupby(groups, observed=True).agg(["count", "sum", "mean"])
    table.columns = ["transactions", "frauds", "fraud_rate_%"]
    table["fraud_rate_%"] = (table["fraud_rate_%"] * 100).round(3)
    print(f"\n--- Fraud rate by age group ({name}) ---")
    print(table.to_string())

print("\n--- Age under 18 ---")
for name, a, y in [("TRAIN", age_train, y_train), ("TEST", age_test, y_test)]:
    m = a < 18
    print(f"{name}: rows = {int(m.sum()):,} | frauds = {int(y[m].sum())} | "
          f"fraud rate = {y[m].mean() * 100:.3f}% (overall {y.mean() * 100:.3f}%)")

print(f"\nCorrelation age vs is_fraud: TRAIN = {age_train.corr(y_train):.4f} | "
      f"TEST = {age_test.corr(y_test):.4f}")