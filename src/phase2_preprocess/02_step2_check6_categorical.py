from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

CAT_COLS = ["category", "gender", "state", "merchant", "job", "city"]


# ---------- 3. Check function (one dataset at a time) ----------
def check_categorical(df, name):
    print("\n" + "=" * 60)
    print(f"CHECK 6 - CATEGORICAL COLUMNS - {name}")
    print("=" * 60)

    # 3.1 Quality of each categorical column
    rows = []
    for col in CAT_COLS:
        s = df[col].astype(str)
        rows.append({
            "column": col,
            "unique": df[col].nunique(),
            "missing": int(df[col].isnull().sum()),
            "blank": int((s.str.strip() == "").sum()),
            "extra_spaces": int((s != s.str.strip()).sum()),
            "case_duplicates": df[col].nunique() - s.str.strip().str.lower().nunique(),
        })
    print("\n--- 3.1 Quality summary ---")
    print(pd.DataFrame(rows).set_index("column").to_string())

    # 3.2 category: counts and fraud rate
    print("\n--- 3.2 category: counts and fraud rate ---")
    cat = df.groupby("category")["is_fraud"].agg(["count", "sum", "mean"])
    cat.columns = ["transactions", "frauds", "fraud_rate_%"]
    cat["fraud_rate_%"] = (cat["fraud_rate_%"] * 100).round(3)
    print(cat.sort_values("fraud_rate_%", ascending=False).to_string())

    # 3.3 gender
    print("\n--- 3.3 gender values ---")
    print(df["gender"].value_counts())

    # 3.4 state
    states = sorted(df["state"].unique())
    print(f"\n--- 3.4 state ({len(states)} values) ---")
    print(states)
    print(f"State codes that are not exactly 2 uppercase letters: "
          f"{(~df['state'].str.fullmatch(r'[A-Z]{2}')).sum()}")

    # 3.5 merchant format
    print("\n--- 3.5 merchant format ---")
    print(f"Merchants NOT starting with 'fraud_': {(~df['merchant'].str.startswith('fraud_')).sum()}")
    print(f"Example merchant names: {df['merchant'].drop_duplicates().head(3).tolist()}")

    # 3.6 Customer attributes should be constant per card
    per_card = df.groupby("cc_num")[["gender", "job", "state", "city"]].nunique()
    print("\n--- 3.6 Cards with more than 1 value ---")
    print((per_card > 1).sum())


# ---------- 4. Run on both datasets separately ----------
check_categorical(train_df, "TRAIN")
check_categorical(test_df, "TEST")

# ---------- 5. Train vs Test comparison (unseen categories) ----------
print("\n" + "=" * 60)
print("TRAIN vs TEST - UNSEEN CATEGORIES")
print("=" * 60)

for col in CAT_COLS:
    train_set, test_set = set(train_df[col]), set(test_df[col])
    only_test = test_set - train_set
    only_train = train_set - test_set
    affected = test_df[col].isin(only_test)
    print(f"\n[{col}]")
    print(f"  Values only in TEST (unseen in train): {len(only_test)}")
    print(f"  Values only in TRAIN                 : {len(only_train)}")
    print(f"  Test rows with an unseen value       : {affected.sum():,} "
          f"({affected.mean() * 100:.3f}%)")
    if col == "state":
        print(f"  States only in TRAIN: {sorted(only_train)}")
        print(f"  States only in TEST : {sorted(only_test)}")
    elif 0 < len(only_test) <= 5:
        print(f"  Unseen values: {sorted(only_test)}")