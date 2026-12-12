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
def check_target(df, name):
    y = df["is_fraud"]

    print("\n" + "=" * 60)
    print(f"CHECK 8 - TARGET (is_fraud) - {name}")
    print("=" * 60)

    print(f"\ndtype                      : {y.dtype}")
    print(f"Missing values             : {y.isnull().sum()}")
    print(f"Unique values              : {sorted(y.unique().tolist())}")
    print(f"Rows NOT equal to 0 or 1   : {(~y.isin([0, 1])).sum()}")

    print("\n--- Class counts ---")
    counts = y.value_counts().sort_index()
    percents = (y.value_counts(normalize=True).sort_index() * 100).round(4)
    print(pd.DataFrame({"count": counts, "percent": percents}))

    print("\n--- Fraud per card (cc_num) ---")
    per_card = df.groupby("cc_num")["is_fraud"].sum()
    n_cards = per_card.shape[0]
    n_fraud_cards = (per_card > 0).sum()
    print(f"Total cards                   : {n_cards:,}")
    print(f"Cards with at least 1 fraud   : {n_fraud_cards:,} ({n_fraud_cards / n_cards * 100:.1f}%)")
    print(f"Max frauds on a single card   : {per_card.max()}")
    print(f"Median frauds per fraud card  : {per_card[per_card > 0].median()}")

    return set(df.loc[y == 1, "cc_num"])


# ---------- 4. Run on both datasets separately ----------
train_fraud_cards = check_target(train_df, "TRAIN")
test_fraud_cards = check_target(test_df, "TEST")

# ---------- 5. Card overlap between Train and Test (descriptive) ----------
print("\n" + "=" * 60)
print("TRAIN vs TEST - CARD OVERLAP")
print("=" * 60)
train_cards, test_cards = set(train_df["cc_num"]), set(test_df["cc_num"])
shared = train_cards & test_cards
print(f"Cards in Train : {len(train_cards):,}")
print(f"Cards in Test  : {len(test_cards):,}")
print(f"Cards in both  : {len(shared):,}")
print(f"Test cards NOT seen in Train: {len(test_cards - train_cards):,}")
test_rows_known = test_df["cc_num"].isin(train_cards).mean() * 100
print(f"Test rows belonging to cards seen in Train: {test_rows_known:.2f}%")