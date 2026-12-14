from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 2. Load the ORIGINAL files (read-only usage) ----------
train_original = pd.read_csv(RAW_DIR / "fraudTrain.csv")
test_original = pd.read_csv(RAW_DIR / "fraudTest.csv")

# ---------- 3. Create independent working copies ----------
train_df = train_original.copy()
test_df = test_original.copy()

# ---------- 4. Verify the copies ----------
print("=" * 60)
print("STEP 1: WORKING COPIES CHECK")
print("=" * 60)

for name, original, work in [("TRAIN", train_original, train_df),
                             ("TEST", test_original, test_df)]:
    print(f"\n--- {name} ---")
    print(f"Original shape      : {original.shape}")
    print(f"Working copy shape  : {work.shape}")
    print(f"Identical content   : {original.equals(work)}")
    print(f"Same object in memory: {original is work}")
    print(f"Fraud count         : {work['is_fraud'].sum():,}")
    print(f"Fraud percentage    : {work['is_fraud'].mean() * 100:.4f}%")

# ---------- 5. Prove the copy is independent ----------
print("\n--- Independence test (temporary change on the copy) ---")
original_value = train_original.loc[0, "amt"]
train_df.loc[0, "amt"] = -999.0
print(f"amt in original after changing the copy: {train_original.loc[0, 'amt']}")
print(f"amt in working copy                    : {train_df.loc[0, 'amt']}")
train_df.loc[0, "amt"] = original_value  # restore the value
print(f"Restored copy equals original          : {train_original.equals(train_df)}")

# ---------- 6. Confirm the two datasets are not mixed ----------
overlap = set(train_df["trans_num"]) & set(test_df["trans_num"])
print("\n--- Train/Test separation ---")
print(f"Shared trans_num between train and test: {len(overlap)}")
print(f"Train last timestamp: {train_df['trans_date_trans_time'].max()}")
print(f"Test first timestamp : {test_df['trans_date_trans_time'].min()}")