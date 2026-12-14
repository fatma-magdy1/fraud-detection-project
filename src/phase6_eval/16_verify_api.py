import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import api  # loads the model bundle

P = ROOT / "data" / "processed"
X = pd.read_parquet(P / "X_test.parquet")
F = pd.read_parquet(P / "F_test.parquet")
D = pd.concat([X.reset_index(drop=True), F.reset_index(drop=True)], axis=1)
saved = pd.read_parquet(ROOT / "dashboard_data" / "dashboard_test.parquet")["proba"].values

# sample: 300 random rows + 100 highest-probability rows
rng = np.random.default_rng(42)
idx = np.unique(np.concatenate([rng.choice(len(D), 300, replace=False),
                                np.argsort(-saved)[:100]]))

diffs, bad = [], 0
for i in idx:
    r = D.iloc[i]
    prev = None if pd.isna(r["prev_mean_amt"]) else float(r["prev_mean_amt"])
    gap = None if pd.isna(r["time_since_prev_h"]) else float(r["time_since_prev_h"])
    t = api.Txn(amt=float(r["amt"]), category=r["category"], hour=int(r["hour"]),
                day_of_week=int(r["day_of_week"]), age=float(r["age"]),
                gender=r["gender"], state=r["state"], city_pop=int(r["city_pop"]),
                lat=float(r["lat"]), long=float(r["long"]),
                merch_lat=float(r["merch_lat"]), merch_long=float(r["merch_long"]),
                prev_mean_amt=prev, time_since_prev_h=gap)
    p = api.score(api.build_row(t))
    d = abs(p - saved[i])
    diffs.append(d)
    if d > 1e-6:
        bad += 1

diffs = np.array(diffs)
print(f"Rows compared: {len(idx)}")
print(f"Max abs difference : {diffs.max():.2e}")
print(f"Mean abs difference: {diffs.mean():.2e}")
print(f"Rows with diff > 1e-6: {bad}")
print("MATCH" if bad == 0 else "MISMATCH - see rows above")