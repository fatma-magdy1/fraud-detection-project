import json
from pathlib import Path
import pandas as pd
from config_features import CORE_FEATURES, EXTENDED_FEATURES, VAL_DAYS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P = PROJECT_ROOT / "data" / "processed"

X_train = pd.read_parquet(P / "X_train.parquet")
F_train = pd.read_parquet(P / "F_train.parquet")
y_train = pd.read_parquet(P / "y_train.parquet")["is_fraud"]
meta_train = pd.read_parquet(P / "meta_train.parquet")
X_test = pd.read_parquet(P / "X_test.parquet")
F_test = pd.read_parquet(P / "F_test.parquet")
y_test = pd.read_parquet(P / "y_test.parquet")["is_fraud"]

D_train = pd.concat([X_train.reset_index(drop=True), F_train.reset_index(drop=True)], axis=1)
D_test = pd.concat([X_test.reset_index(drop=True), F_test.reset_index(drop=True)], axis=1)

# ---------- Temporal split of TRAIN (last VAL_DAYS days -> validation) ----------
unix = meta_train["unix_time"]
val_start = int(unix.max() - VAL_DAYS * 86400)
is_val = (unix > val_start).values
n_val = int(is_val.sum())

sub, val = D_train[~is_val], D_train[is_val]
y_sub, y_val = y_train[~is_val], y_train[is_val]

print("=" * 60)
print("PHASE 4 - STEP 1: TEMPORAL SPLIT")
print("=" * 60)
for name, d, y in [("SUB-TRAIN", sub, y_sub), ("VALIDATION", val, y_val), ("TEST", D_test, y_test)]:
    t = d["trans_date_trans_time"]
    print(f"{name:<11}: rows = {len(d):>9,} | frauds = {int(y.sum()):>5,} | "
          f"rate = {y.mean() * 100:.4f}% | {t.min()} -> {t.max()}")

print(f"\nValidation rows are exactly the last block of Train: "
      f"{bool(is_val[-n_val:].all() and not is_val[:-n_val].any())}")
print(f"Max unix_time sub-train < min unix_time validation: "
      f"{unix[~is_val].max() < unix[is_val].min()}")

# ---------- Feature lists ----------
print(f"\nCORE ({len(CORE_FEATURES)}): {CORE_FEATURES}")
print(f"EXTENDED ({len(EXTENDED_FEATURES)}): {EXTENDED_FEATURES}")
print(f"Features missing from data: {[c for c in EXTENDED_FEATURES if c not in D_train.columns]}")

# ---------- NaN and unseen categories (info for preprocessing, fitted on SUB-TRAIN only) ----------
print("\nMissing values (sub-train / validation / test):")
miss = pd.DataFrame({"sub": sub[EXTENDED_FEATURES].isnull().sum(),
                     "val": val[EXTENDED_FEATURES].isnull().sum(),
                     "test": D_test[EXTENDED_FEATURES].isnull().sum()})
print(miss[miss.sum(axis=1) > 0].to_string())

print("\nCategories not seen in sub-train:")
for col in ["category", "gender", "state"]:
    for name, d in [("validation", val), ("test", D_test)]:
        unseen = set(d[col]) - set(sub[col])
        print(f"  {col:<9} in {name:<10}: {len(unseen)} {sorted(unseen)[:5]}")

# ---------- Class weight ratio (computed from sub-train only) ----------
neg, pos = int((y_sub == 0).sum()), int((y_sub == 1).sum())
print(f"\nSub-train legitimate / fraud ratio (for class weight): {neg / pos:.1f}")

# ---------- Save split info ----------
info = {"val_days": VAL_DAYS, "val_start_unix_time": val_start,
        "sub_rows": len(sub), "val_rows": len(val),
        "core": CORE_FEATURES, "extended": EXTENDED_FEATURES}
(P / "split_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(f"\nSaved: {P / 'split_info.json'}")