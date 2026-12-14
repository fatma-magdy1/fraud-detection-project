from pathlib import Path
import numpy as np
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# ---------- 3. Valid geographic ranges ----------
VALID_RANGES = {
    "lat": (-90, 90),
    "long": (-180, 180),
    "merch_lat": (-90, 90),
    "merch_long": (-180, 180),
}


# ---------- 4. Check function ----------
def check_coordinates(df, name):
    print("\n" + "=" * 60)
    print(f"CHECK 2 - COORDINATE VALIDITY - {name}")
    print("=" * 60)

    rows = []
    for col, (low, high) in VALID_RANGES.items():
        s = df[col]
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing": int(s.isnull().sum()),
            "infinite": int(np.isinf(s).sum()),
            "out_of_range": int(((s < low) | (s > high)).sum()),
            "min": s.min(),
            "max": s.max(),
            "mean": s.mean(),
        })

    summary = pd.DataFrame(rows).set_index("column")
    print(summary.to_string())

    total_invalid = summary["out_of_range"].sum() + summary["missing"].sum() + summary["infinite"].sum()
    print(f"\nTotal invalid coordinate values: {total_invalid}")
    return summary


# ---------- 5. Run on both datasets separately ----------
train_summary = check_coordinates(train_df, "TRAIN")
test_summary = check_coordinates(test_df, "TEST")

# ---------- 6. Direct comparison of ranges ----------
print("\n" + "=" * 60)
print("TRAIN vs TEST - COORDINATE RANGES")
print("=" * 60)
comparison = pd.DataFrame({
    "train_min": train_summary["min"],
    "test_min": test_summary["min"],
    "train_max": train_summary["max"],
    "test_max": test_summary["max"],
})
print(comparison.to_string())