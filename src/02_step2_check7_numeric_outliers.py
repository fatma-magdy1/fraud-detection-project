from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

NUM_COLS = ["city_pop", "lat", "long", "merch_lat", "merch_long"]

# ---------- 3. IQR fences computed from TRAIN only ----------
fences = {}
for col in NUM_COLS:
    q1, q3 = train_df[col].quantile(0.25), train_df[col].quantile(0.75)
    iqr = q3 - q1
    fences[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

print("IQR fences (computed from TRAIN only):")
print(pd.DataFrame(fences, index=["lower", "upper"]).T.to_string())


# ---------- 4. Check function ----------
def check_numeric(df, name):
    print("\n" + "=" * 60)
    print(f"CHECK 7 - NUMERIC OUTLIERS - {name}")
    print("=" * 60)

    rows = []
    for col in NUM_COLS:
        s = df[col]
        low, high = fences[col]
        below, above = (s < low).sum(), (s > high).sum()
        rows.append({
            "column": col,
            "min": s.min(),
            "median": s.median(),
            "mean": s.mean(),
            "max": s.max(),
            "skew": s.skew(),
            "below_fence": int(below),
            "above_fence": int(above),
            "outside_%": (below + above) / len(df) * 100,
        })
    print("\n--- 4.1 Distribution and outliers ---")
    print(pd.DataFrame(rows).set_index("column").to_string())

    # city_pop details
    cp = df["city_pop"]
    print("\n--- 4.2 city_pop details ---")
    print(f"Zero or negative city_pop: {(cp <= 0).sum():,}")
    print(f"Cities with more than 1 city_pop value: "
          f"{(df.groupby('city')['city_pop'].nunique() > 1).sum()}")
    print(cp.describe(percentiles=[0.5, 0.9, 0.99]).to_string())

    # fraud rate for city_pop above the train fence (descriptive only)
    high = cp > fences["city_pop"][1]
    print("\n--- 4.3 Fraud rate by city_pop level (descriptive) ---")
    print(f"city_pop <= fence: {df.loc[~high, 'is_fraud'].mean() * 100:.3f}%  ({(~high).sum():,} rows)")
    print(f"city_pop >  fence: {df.loc[high, 'is_fraud'].mean() * 100:.3f}%  ({high.sum():,} rows)")

    # zip validity
    z = df["zip"]
    print("\n--- 4.4 zip validity ---")
    print(f"dtype: {z.dtype} | min: {z.min()} | max: {z.max()}")
    print(f"zip < 10000 (would be 4 digits, leading zero lost): {(z < 10000).sum():,}")
    print(f"zip > 99999 (more than 5 digits)                  : {(z > 99999).sum():,}")


# ---------- 5. Run on both datasets separately ----------
check_numeric(train_df, "TRAIN")
check_numeric(test_df, "TEST")