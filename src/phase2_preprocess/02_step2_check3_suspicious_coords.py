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
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

# ---------- 3. Rough US bounding boxes (lat_min, lat_max, lon_min, lon_max) ----------
US_BOXES = {
    "contiguous": (24.0, 50.0, -125.0, -66.5),
    "alaska": (51.0, 72.0, -180.0, -129.0),
    "hawaii": (18.5, 22.5, -161.0, -154.5),
}


def inside_us(lat, lon):
    """True for points that fall inside at least one rough US box."""
    mask = pd.Series(False, index=lat.index)
    for lat_min, lat_max, lon_min, lon_max in US_BOXES.values():
        mask |= lat.between(lat_min, lat_max) & lon.between(lon_min, lon_max)
    return mask


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two points on Earth."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


# ---------- 4. Check function ----------
def check_suspicious(df, name):
    n = len(df)
    print("\n" + "=" * 60)
    print(f"CHECK 3 - SUSPICIOUS COORDINATES - {name}")
    print("=" * 60)

    # 4.1 Near (0, 0)
    near_zero_cust = ((df["lat"].abs() < 1) & (df["long"].abs() < 1)).sum()
    near_zero_merch = ((df["merch_lat"].abs() < 1) & (df["merch_long"].abs() < 1)).sum()
    print("\n--- 4.1 Points near (0, 0) ---")
    print(f"Customer rows near (0,0): {near_zero_cust:,}")
    print(f"Merchant rows near (0,0): {near_zero_merch:,}")

    # 4.2 Outside rough US boxes
    cust_out = ~inside_us(df["lat"], df["long"])
    merch_out = ~inside_us(df["merch_lat"], df["merch_long"])
    print("\n--- 4.2 Outside rough US boxes ---")
    print(f"Customer rows outside: {cust_out.sum():,} ({cust_out.mean() * 100:.3f}%)")
    print(f"Merchant rows outside: {merch_out.sum():,} ({merch_out.mean() * 100:.3f}%)")
    if merch_out.sum() > 0:
        print("\nExamples of merchant points outside (first 5):")
        print(df.loc[merch_out, ["merchant", "state", "lat", "long", "merch_lat", "merch_long", "is_fraud"]].head(5))

    # 4.3 Customer location consistency
    per_card = df.groupby("cc_num")[["lat", "long"]].nunique()
    print("\n--- 4.3 Customer location consistency ---")
    print(f"Unique cards (cc_num)                        : {df['cc_num'].nunique():,}")
    print(f"Cards with more than 1 lat value             : {(per_card['lat'] > 1).sum()}")
    print(f"Cards with more than 1 long value            : {(per_card['long'] > 1).sum()}")

    # 4.4 Merchant coordinates behaviour
    print("\n--- 4.4 Merchant coordinates ---")
    print(f"Unique merchants (names)       : {df['merchant'].nunique():,}")
    print(f"Unique merch_lat values        : {df['merch_lat'].nunique():,}")
    print("Note: if merch_lat values >> merchant names, the merchant location changes per transaction.")

    # 4.5 Customer-merchant distance (temporary, for inspection only)
    dist = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    print("\n--- 4.5 Customer-merchant distance (km) ---")
    print(dist.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]))
    print(f"Rows with distance == 0      : {(dist == 0).sum():,}")
    print(f"Rows with distance > 100 km  : {(dist > 100).sum():,} ({(dist > 100).mean() * 100:.2f}%)")
    print(f"Rows with distance > 150 km  : {(dist > 150).sum():,} ({(dist > 150).mean() * 100:.2f}%)")

    return {
        "max_dist": dist.max(),
        "median_dist": dist.median(),
        "cust_out": int(cust_out.sum()),
        "merch_out": int(merch_out.sum()),
    }


# ---------- 5. Run on both datasets separately ----------
train_info = check_suspicious(train_df, "TRAIN")
test_info = check_suspicious(test_df, "TEST")

# ---------- 6. Comparison ----------
print("\n" + "=" * 60)
print("TRAIN vs TEST - SUMMARY")
print("=" * 60)
print(pd.DataFrame({"train": train_info, "test": test_info}).to_string())