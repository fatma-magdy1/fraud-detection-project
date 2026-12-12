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
def check_unix_time(df, name):
    print("\n" + "=" * 60)
    print(f"CHECK 5 - UNIX TIME CONSISTENCY - {name}")
    print("=" * 60)

    # Temporary series (the DataFrame itself is NOT modified)
    trans_dt = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    # Convert the datetime to seconds since 1970-01-01 (treated as UTC)
    computed = (trans_dt - pd.Timestamp("1970-01-01")).dt.total_seconds().astype("int64")
    diff = df["unix_time"] - computed

    # 3.1 Direct comparison
    print("\n--- 3.1 unix_time vs computed from timestamp ---")
    print(f"Rows where unix_time == computed: {(diff == 0).sum():,} of {len(df):,}")
    print(f"Rows with a difference          : {(diff != 0).sum():,}")
    print("Distinct differences (seconds) and their counts:")
    print(diff.value_counts().head(10))

    # 3.2 Is unix_time ordered?
    print("\n--- 3.2 unix_time order ---")
    print(f"unix_time sorted already        : {df['unix_time'].is_monotonic_increasing}")
    print(f"Rows where unix_time goes back  : {(df['unix_time'].diff() < 0).sum():,}")

    # 3.3 Show rows where time goes backwards (timestamp column)
    back = trans_dt.diff() < pd.Timedelta(0)
    if back.sum() > 0:
        print("\n--- 3.3 Rows where the timestamp goes backwards ---")
        idx = df.index[back]
        for i in idx:
            pos = df.index.get_loc(i)
            print(df.iloc[max(pos - 2, 0): pos + 2][
                ["trans_date_trans_time", "unix_time", "cc_num", "is_fraud"]
            ])
            print(f"Row position: {pos}")
    else:
        print("\n--- 3.3 No backwards timestamps ---")

    # 3.4 Duplicate timestamps (informational)
    print("\n--- 3.4 Duplicate timestamps ---")
    print(f"Rows sharing a timestamp with another row: "
          f"{df['trans_date_trans_time'].duplicated(keep=False).sum():,}")


# ---------- 4. Run on both datasets separately ----------
check_unix_time(train_df, "TRAIN")
check_unix_time(test_df, "TEST")