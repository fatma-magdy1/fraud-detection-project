from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 2. Decisions (same as Step 4) ----------
DROP_COLS = ["Unnamed: 0", "trans_num", "first", "last", "street", "zip"]
META_COLS = ["cc_num", "unix_time"]
TARGET = "is_fraud"


def handle_columns(df):
    df = df.copy()
    df = df.sort_values("unix_time", kind="stable").reset_index(drop=True)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    df["dob"] = pd.to_datetime(df["dob"], format="%Y-%m-%d")
    y = df[[TARGET]].copy()          # kept as a 1-column table so it saves cleanly
    meta = df[META_COLS].copy()
    X = df.drop(columns=DROP_COLS + META_COLS + [TARGET])
    return X, y, meta


# ---------- 3. Process and save each dataset separately ----------
results = {}
for name, filename in [("train", "fraudTrain.csv"), ("test", "fraudTest.csv")]:
    raw = pd.read_csv(RAW_DIR / filename)
    X, y, meta = handle_columns(raw.copy())
    X.to_parquet(PROCESSED_DIR / f"X_{name}.parquet", index=False)
    y.to_parquet(PROCESSED_DIR / f"y_{name}.parquet", index=False)
    meta.to_parquet(PROCESSED_DIR / f"meta_{name}.parquet", index=False)
    results[name] = (X, y, meta)

# ---------- 4. Reload from disk and verify ----------
print("=" * 60)
print("STEP 5 - VERIFY SAVED FILES")
print("=" * 60)
for name in ["train", "test"]:
    X, y, meta = results[name]
    X2 = pd.read_parquet(PROCESSED_DIR / f"X_{name}.parquet")
    y2 = pd.read_parquet(PROCESSED_DIR / f"y_{name}.parquet")
    m2 = pd.read_parquet(PROCESSED_DIR / f"meta_{name}.parquet")
    print(f"\n--- {name.upper()} ---")
    print(f"X reloaded shape       : {X2.shape} | identical to memory: {X.equals(X2)}")
    print(f"y reloaded shape       : {y2.shape} | identical to memory: {y.equals(y2)}")
    print(f"meta reloaded shape    : {m2.shape} | identical to memory: {meta.equals(m2)}")
    print(f"Fraud count / rate     : {int(y2[TARGET].sum()):,} / {y2[TARGET].mean() * 100:.4f}%")
    print(f"is_fraud in X          : {TARGET in X2.columns}")
    print(f"Datetime columns kept  : {[c for c in X2.columns if str(X2[c].dtype).startswith('datetime')]}")

print("\n--- Files in data/processed ---")
for p in sorted(PROCESSED_DIR.glob("*.parquet")):
    print(f"{p.name:<22} {p.stat().st_size / 1024 / 1024:8.2f} MB")

print("\n--- Originals untouched ---")
for filename in ["fraudTrain.csv", "fraudTest.csv"]:
    print(f"{filename}: {pd.read_csv(RAW_DIR / filename).shape}")