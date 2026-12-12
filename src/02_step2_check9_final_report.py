from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "reports" / "phase2_step2_quality_report.md"

# ---------- 2. Load originals and make working copies ----------
train_df = pd.read_csv(RAW_DIR / "fraudTrain.csv").copy()
test_df = pd.read_csv(RAW_DIR / "fraudTest.csv").copy()

pd.set_option("display.width", 200)

# ---------- 3. Reference values computed from TRAIN only ----------
q1, q3 = train_df["amt"].quantile(0.25), train_df["amt"].quantile(0.75)
AMT_FENCE = q3 + 1.5 * (q3 - q1)


# ---------- 4. Summary function (one dataset at a time) ----------
def summarize(df):
    trans = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    dob = pd.to_datetime(df["dob"], format="%Y-%m-%d", errors="coerce")
    age = (trans - dob).dt.days / 365.25
    computed = (trans - pd.Timestamp("1970-01-01")).dt.total_seconds().astype("int64")
    unix_diff_days = sorted(((df["unix_time"] - computed) / 86400).unique().tolist())
    coord_cols = ["lat", "long", "merch_lat", "merch_long"]
    bad_coords = (
        ((df[["lat", "merch_lat"]].abs() > 90).sum().sum())
        + ((df[["long", "merch_long"]].abs() > 180).sum().sum())
        + df[coord_cols].isnull().sum().sum()
    )
    per_card_fraud = df.groupby("cc_num")["is_fraud"].sum()

    return {
        "rows": len(df),
        "columns": df.shape[1],
        "first_transaction": str(trans.min()),
        "last_transaction": str(trans.max()),
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.drop(columns=["Unnamed: 0"]).duplicated().sum()),
        "duplicate_trans_num": int(df["trans_num"].duplicated().sum()),
        "fraud_count": int(df["is_fraud"].sum()),
        "fraud_rate_%": round(df["is_fraud"].mean() * 100, 4),
        "target_values_not_0_1": int((~df["is_fraud"].isin([0, 1])).sum()),
        "amt_negative_or_zero": int((df["amt"] <= 0).sum()),
        "amt_median": round(df["amt"].median(), 2),
        "amt_max": round(df["amt"].max(), 2),
        "amt_above_train_fence_%": round((df["amt"] > AMT_FENCE).mean() * 100, 2),
        "invalid_coordinates": int(bad_coords),
        "unparseable_dates": int(trans.isnull().sum() + dob.isnull().sum()),
        "age_under_18_rows": int((age < 18).sum()),
        "timestamp_goes_backwards": int((trans.diff() < pd.Timedelta(0)).sum()),
        "unix_time_offset_days": ", ".join(f"{d:.0f}" for d in unix_diff_days),
        "city_pop_skew": round(df["city_pop"].skew(), 2),
        "zip_below_10000_rows": int((df["zip"] < 10000).sum()),
        "unique_cards": df["cc_num"].nunique(),
        "cards_with_fraud": int((per_card_fraud > 0).sum()),
    }


train_summary = summarize(train_df)
test_summary = summarize(test_df)
comparison = pd.DataFrame({"train": train_summary, "test": test_summary})

# ---------- 5. Unseen categories in TEST ----------
unseen_lines = []
for col in ["category", "gender", "state", "merchant", "job", "city"]:
    only_test = set(test_df[col]) - set(train_df[col])
    affected = test_df[col].isin(only_test).sum()
    unseen_lines.append(f"{col:<10}: {len(only_test)} unseen values, {affected:,} test rows affected "
                        f"({affected / len(test_df) * 100:.3f}%)")

# ---------- 6. Card overlap ----------
train_cards, test_cards = set(train_df["cc_num"]), set(test_df["cc_num"])
rows_known = test_df["cc_num"].isin(train_cards).mean() * 100
overlap_lines = [
    f"Cards in both datasets          : {len(train_cards & test_cards):,}",
    f"Test cards not seen in Train    : {len(test_cards - train_cards):,}",
    f"Test rows from cards seen in Train: {rows_known:.2f}%",
]

# ---------- 7. Verify the 'timestamp goes backwards' explanation ----------
trans_train = pd.to_datetime(train_df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
back_idx = train_df.index[trans_train.diff() < pd.Timedelta(0)]
unix_as_date = pd.to_datetime(train_df["unix_time"], unit="s")
feb29_rows = int(((unix_as_date.dt.month == 2) & (unix_as_date.dt.day == 29)).sum())
text_feb28_2019 = int((train_df["trans_date_trans_time"].str[:10] == "2019-02-28").sum())

backward_lines = []
for i in back_idx:
    backward_lines.append(
        f"Row index {i}: text timestamp = {train_df.loc[i, 'trans_date_trans_time']} | "
        f"unix_time converted to a date = {unix_as_date.loc[i]}"
    )
backward_lines.append(f"Train rows whose unix_time date is Feb 29 : {feb29_rows:,}")
backward_lines.append(f"Train rows whose text date is 2019-02-28  : {text_feb28_2019:,}")

# ---------- 8. Build and save the report (UTF-8) ----------
lines = [
    "# Phase 2 - Step 2: Data Quality Report",
    "",
    "All numbers below are computed from the original CSV files at run time. No data was modified.",
    "",
    "## 1. Train vs Test comparison",
    "```",
    comparison.to_string(),
    "```",
    "",
    f"amt upper fence (Q3 + 1.5*IQR, computed from TRAIN only): {AMT_FENCE:.2f}",
    "",
    "## 2. Categories in Test that do not exist in Train",
    "```",
    *unseen_lines,
    "```",
    "",
    "## 3. Card overlap between Train and Test",
    "```",
    *overlap_lines,
    "```",
    "",
    "## 4. Check of the 'timestamp goes backwards' row (Train)",
    "```",
    *backward_lines,
    "```",
    "",
    "## 5. Decisions carried to the next steps",
    "- No rows were deleted in this step.",
    "- amt: keep all values (large amounts are valid).",
    "- unix_time: not used as a feature; sort by unix_time when ordering is needed (decided in Step 4).",
    "- Identifier-like columns (cc_num, street, first, last, zip, ...): decided in Step 3.",
    "- Encoding, scaling and log transforms: postponed to the model training phase (fit on Train only).",
    "- Documented limitations: simulated data (ages under 18, merchant location changes per transaction).",
]

REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to: {REPORT_PATH}")