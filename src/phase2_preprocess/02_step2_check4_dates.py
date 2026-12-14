from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)


# ---------- 3. Check function ----------
def check_dates(df, name):
    print("\n" + "=" * 60)
    print(f"CHECK 4 - DATES - {name}")
    print("=" * 60)

    # Temporary parsed series (the DataFrame itself is NOT modified)
    trans_dt = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    dob_dt = pd.to_datetime(df["dob"], format="%Y-%m-%d", errors="coerce")

    # 3.1 Parsing
    print("\n--- 3.1 Parsing ---")
    print(f"trans_date_trans_time unparseable: {trans_dt.isnull().sum()}")
    print(f"dob unparseable                  : {dob_dt.isnull().sum()}")

    # 3.2 Ranges
    print("\n--- 3.2 Ranges ---")
    print(f"Transaction time: {trans_dt.min()}  ->  {trans_dt.max()}")
    print(f"dob             : {dob_dt.min()}  ->  {dob_dt.max()}")
    print(f"dob after first transaction date: {(dob_dt > trans_dt.min()).sum()}")

    # 3.3 Age at transaction time (approximate, for inspection only)
    age = (trans_dt - dob_dt).dt.days / 365.25
    print("\n--- 3.3 Age at transaction time (years) ---")
    print(age.describe(percentiles=[0.01, 0.5, 0.99]).round(1))
    print(f"Age < 18  : {(age < 18).sum():,}")
    print(f"Age > 100 : {(age > 100).sum():,}")

    # 3.4 Row order
    print("\n--- 3.4 Chronological order ---")
    print(f"Rows sorted by time already: {trans_dt.is_monotonic_increasing}")
    print(f"Rows where time goes backwards: {(trans_dt.diff() < pd.Timedelta(0)).sum():,}")

    # 3.5 Monthly distribution
    print("\n--- 3.5 Transactions and fraud per month ---")
    monthly = df.groupby(trans_dt.dt.to_period("M"))["is_fraud"].agg(["count", "sum", "mean"])
    monthly.columns = ["transactions", "frauds", "fraud_rate"]
    monthly["fraud_rate"] = (monthly["fraud_rate"] * 100).round(3)
    print(monthly.to_string())

    # 3.6 dob consistency per card
    per_card = df.groupby("cc_num")["dob"].nunique()
    print("\n--- 3.6 dob consistency per card ---")
    print(f"Cards with more than 1 dob: {(per_card > 1).sum()}")


# ---------- 4. Run on both datasets separately ----------
check_dates(train_df, "TRAIN")
check_dates(test_df, "TEST")