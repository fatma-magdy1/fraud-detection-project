from pathlib import Path
import numpy as np
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase2_step3_column_report.md"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 100)

report = []


def out(text=""):
    """Print a line and keep it for the saved report."""
    print(text)
    report.append(str(text))


# ---------- 3. Column profile (one dataset at a time) ----------
def column_profile(df):
    n = len(df)
    per_card = df.groupby("cc_num").nunique()
    rows = []
    for col in df.columns:
        u = df[col].nunique()
        # cc_num is the grouping key itself, so it has exactly 1 value per card
        max_per_card = 1 if col == "cc_num" else int(per_card[col].max())
        rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "unique": u,
            "unique_%": round(u / n * 100, 4),
            "max_values_per_card": max_per_card,
        })
    return pd.DataFrame(rows).set_index("column")


for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    out(f"\n## A. Column profile - {name}")
    out("max_values_per_card = 1 means the column never changes for the same card (it describes the customer).")
    out("```")
    out(column_profile(df).to_string())
    out("```")

# ---------- 4. Share of Test rows whose value was seen in Train ----------
out("\n## B. Test rows whose value also exists in Train")
out("```")
for col in ["Unnamed: 0", "cc_num", "merchant", "category", "first", "last", "gender",
            "street", "city", "state", "zip", "job", "dob", "trans_num"]:
    seen = test_df[col].isin(set(train_df[col])).mean() * 100
    out(f"{col:<12}: {seen:7.3f}%")
out("```")

# ---------- 5. Unnamed: 0 ----------
out("\n## C. Unnamed: 0")
out("```")
for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    is_row_number = bool((df["Unnamed: 0"].to_numpy() == np.arange(len(df))).all())
    corr = df["Unnamed: 0"].corr(df["is_fraud"])
    out(f"{name}: equals 0..n-1 = {is_row_number} | min = {df['Unnamed: 0'].min()} | "
        f"max = {df['Unnamed: 0'].max()} | corr with is_fraud = {corr:.4f}")
out("```")

# ---------- 6. trans_num ----------
out("\n## D. trans_num format")
out("```")
for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    is_hex32 = df["trans_num"].str.fullmatch(r"[0-9a-f]{32}").mean() * 100
    out(f"{name}: unique = {df['trans_num'].nunique():,} of {len(df):,} | "
        f"rows that are 32 hex characters = {is_hex32:.2f}%")
out("```")

# ---------- 7. Do personal columns identify the card one-to-one? ----------
out("\n## E. Customer identity columns")
out("```")
for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    cards = df["cc_num"].nunique()
    combo = df[["cc_num", "first", "last", "dob", "street"]].drop_duplicates().shape[0]
    zips = df[["cc_num", "zip"]].drop_duplicates().shape[0]
    out(f"{name}: cards = {cards} | distinct (cc_num, first, last, dob, street) = {combo} | "
        f"distinct (cc_num, zip) = {zips}")
out("```")

# ---------- 8. merchant vs category ----------
out("\n## F. merchant")
out("```")
for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
    cats_per_merchant = df.groupby("merchant")["category"].nunique()
    out(f"{name}: merchants = {df['merchant'].nunique()} | max categories for one merchant = "
        f"{cats_per_merchant.max()} | merchants with more than 1 category = {(cats_per_merchant > 1).sum()}")
out("```")

# ---------- 9. Card-level fraud rate: Train vs Test (descriptive) ----------
out("\n## G. Card-level fraud rate: Train vs Test (descriptive)")
train_rate = train_df.groupby("cc_num")["is_fraud"].mean()
test_rate = test_df.groupby("cc_num")["is_fraud"].mean()
shared = train_rate.index.intersection(test_rate.index)
corr_cards = train_rate[shared].corr(test_rate[shared])
out("```")
out(f"Shared cards: {len(shared)}")
out(f"Correlation between a card's fraud rate in Train and in Test: {corr_cards:.4f}")
out("```")

# ---------- 10. Save the report (UTF-8) ----------
REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
print(f"\nReport saved to: {REPORT_PATH}")