from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ---------- 1. Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 2. Load the data ----------
train = pd.read_csv(RAW_DIR / "fraudTrain.csv")
test = pd.read_csv(RAW_DIR / "fraudTest.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


# ---------- 3. Helper function ----------
def explore(df, name):
    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    # Shape
    print(f"\nRows: {df.shape[0]:,} | Columns: {df.shape[1]}")

    # Column names and data types
    print("\n--- Data types ---")
    print(df.dtypes)

    # First rows
    print("\n--- First 3 rows ---")
    print(df.head(3))

    # Class distribution
    print("\n--- Class distribution (is_fraud) ---")
    counts = df["is_fraud"].value_counts()
    percents = df["is_fraud"].value_counts(normalize=True) * 100
    print(pd.DataFrame({"count": counts, "percent": percents.round(4)}))

    # Missing values
    print("\n--- Missing values per column ---")
    print(df.isnull().sum())
    print(f"Total missing values: {df.isnull().sum().sum()}")

    # Duplicates
    no_index = df.drop(columns=["Unnamed: 0"], errors="ignore")
    print("\n--- Duplicates ---")
    print(f"Fully duplicated rows (ignoring the index column): {no_index.duplicated().sum()}")
    print(f"Duplicated trans_num values: {df['trans_num'].duplicated().sum()}")

    # Time range
    dates = pd.to_datetime(df["trans_date_trans_time"])
    print("\n--- Time range ---")
    print(f"From: {dates.min()}  To: {dates.max()}")

    # Number of unique values per column
    print("\n--- Unique values per column ---")
    print(df.nunique())

    # Numeric summary
    print("\n--- Summary of 'amt' ---")
    print(df["amt"].describe())


# ---------- 4. Run on both files ----------
explore(train, "fraudTrain.csv")
explore(test, "fraudTest.csv")

# ---------- 5. Compare columns of both files ----------
print("\nSame columns in both files? ->", list(train.columns) == list(test.columns))

# ---------- 6. Visualize class distribution ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, df, name in zip(axes, [train, test], ["Train", "Test"]):
    counts = df["is_fraud"].value_counts().sort_index()
    total = counts.sum()
    bars = ax.bar(["Legitimate (0)", "Fraud (1)"], counts.values,
                  color=["steelblue", "crimson"])
    ax.set_title(f"{name} set: class distribution")
    ax.set_ylabel("Number of transactions")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{value:,}\n({value / total * 100:.3f}%)",
                ha="center", va="bottom")

plt.tight_layout()
plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=150)
plt.show()

