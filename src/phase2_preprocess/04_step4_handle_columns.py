from pathlib import Path
import pandas as pd

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ---------- 2. Load originals and make working copies ----------
train_original = pd.read_csv(RAW_DIR / "fraudTrain.csv")
test_original = pd.read_csv(RAW_DIR / "fraudTest.csv")
train_df = train_original.copy()
test_df = test_original.copy()

# ---------- 3. Decisions ----------
DROP_COLS = ["Unnamed: 0", "trans_num", "first", "last", "street", "zip"]
META_COLS = ["cc_num", "unix_time"]
TARGET = "is_fraud"


# ---------- 4. Handle one dataset at a time ----------
def handle_columns(df):
    df = df.copy()
    df = df.sort_values("unix_time", kind="stable").reset_index(drop=True)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S")
    df["dob"] = pd.to_datetime(df["dob"], format="%Y-%m-%d")

    y = df[TARGET].copy()
    meta = df[META_COLS].copy()
    X = df.drop(columns=DROP_COLS + META_COLS + [TARGET])
    return X, y, meta


X_train, y_train, meta_train = handle_columns(train_df)
X_test, y_test, meta_test = handle_columns(test_df)

# ---------- 5. Verification ----------
for name, X, y, meta, original in [("TRAIN", X_train, y_train, meta_train, train_original),
                                   ("TEST", X_test, y_test, meta_test, test_original)]:
    print("\n" + "=" * 60)
    print(f"STEP 4 CHECK - {name}")
    print("=" * 60)
    print(f"Original shape (untouched)   : {original.shape}")
    print(f"X shape / y length / meta    : {X.shape} / {len(y):,} / {meta.shape}")
    print(f"Columns accounted for        : {X.shape[1] + len(DROP_COLS) + len(META_COLS) + 1} of {original.shape[1]}")
    print(f"is_fraud in X                : {TARGET in X.columns}")
    print(f"Fraud count / rate           : {int(y.sum()):,} / {y.mean() * 100:.4f}%")
    print(f"unix_time sorted             : {meta['unix_time'].is_monotonic_increasing}")
    print(f"Text timestamp goes backwards: {(X['trans_date_trans_time'].diff() < pd.Timedelta(0)).sum()}")
    print(f"Missing values in X          : {int(X.isnull().sum().sum())}")
    print("\nFeature dtypes:")
    print(X.dtypes.to_string())

print("\n" + "=" * 60)
print("TRAIN vs TEST SEPARATION")
print("=" * 60)
print(f"Last Train unix_time  : {meta_train['unix_time'].max()}")
print(f"First Test unix_time  : {meta_test['unix_time'].min()}")
print(f"Test starts after Train ends: {meta_test['unix_time'].min() > meta_train['unix_time'].max()}")
print(f"Same feature columns in both: {list(X_train.columns) == list(X_test.columns)}")