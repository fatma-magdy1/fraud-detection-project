from pathlib import Path
import pandas as pd
import numpy as np

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


# ---------- 3. Check function ----------
def check_amount(df, name):
    amt = df["amt"]
    n = len(df)

    print("\n" + "=" * 60)
    print(f"CHECK 1 - AMOUNT (amt) - {name}")
    print("=" * 60)

    # 3.1 Basic validity
    print(f"\nData type              : {amt.dtype}")
    print(f"Missing values         : {amt.isnull().sum()}")
    print(f"Negative amounts (<0)  : {(amt < 0).sum():,}")
    print(f"Zero amounts (==0)     : {(amt == 0).sum():,}")
    print(f"Minimum amount         : {amt.min():,.2f}")
    print(f"Maximum amount         : {amt.max():,.2f}")

    # 3.2 Distribution summary with high percentiles
    print("\n--- Distribution (percentiles) ---")
    print(amt.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]))

    # 3.3 Outlier detection using IQR (statistical, NOT a deletion rule)
    q1, q3 = amt.quantile(0.25), amt.quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    extreme_fence = q3 + 3 * iqr
    n_mild = (amt > upper_fence).sum()
    n_extreme = (amt > extreme_fence).sum()

    print("\n--- Outliers (IQR method) ---")
    print(f"Q1 = {q1:,.2f} | Q3 = {q3:,.2f} | IQR = {iqr:,.2f}")
    print(f"Upper fence (Q3 + 1.5*IQR): {upper_fence:,.2f}")
    print(f"Rows above upper fence    : {n_mild:,} ({n_mild / n * 100:.2f}%)")
    print(f"Extreme fence (Q3 + 3*IQR): {extreme_fence:,.2f}")
    print(f"Rows above extreme fence  : {n_extreme:,} ({n_extreme / n * 100:.2f}%)")

    # 3.4 Top 10 largest amounts and their labels
    print("\n--- Top 10 largest amounts ---")
    print(df.nlargest(10, "amt")[["trans_date_trans_time", "category", "amt", "is_fraud"]])

    # 3.5 Fraud rate: normal vs high amounts
    print("\n--- Fraud rate by amount level ---")
    normal = df[amt <= upper_fence]
    high = df[amt > upper_fence]
    print(f"Fraud rate (amt <= fence): {normal['is_fraud'].mean() * 100:.3f}%  ({len(normal):,} rows)")
    print(f"Fraud rate (amt >  fence): {high['is_fraud'].mean() * 100:.3f}%  ({len(high):,} rows)")

    # 3.6 Amount statistics by class
    print("\n--- Amount by class (0 = legitimate, 1 = fraud) ---")
    print(df.groupby("is_fraud")["amt"].describe()[["count", "mean", "50%", "max"]])

    return {"upper_fence": upper_fence}


# ---------- 4. Run on both datasets separately ----------
train_info = check_amount(train_df, "TRAIN")
test_info = check_amount(test_df, "TEST")

# ---------- 5. Direct comparison ----------
print("\n" + "=" * 60)
print("TRAIN vs TEST - AMOUNT COMPARISON")
print("=" * 60)
comparison = pd.DataFrame({
    "train": train_df["amt"].describe(),
    "test": test_df["amt"].describe(),
})
print(comparison)
print(f"\nTest rows above the TRAIN upper fence ({train_info['upper_fence']:,.2f}): "
      f"{(test_df['amt'] > train_info['upper_fence']).sum():,}")