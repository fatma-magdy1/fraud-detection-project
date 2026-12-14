"""Exports web/data/data.json (KPIs, hourly trend, rows + ban reasons) for the dashboard."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_parquet(ROOT / "dashboard_data" / "dashboard_test.parquet")
THR = 0.3265
risky = set(df.groupby("category").actual_fraud.mean().nlargest(3).index)   # top-3 fraud-rate categories

tp, fp, fn = [int((df.outcome == k).sum()) for k in ("TP", "FP", "FN")]
kpi = {"total": len(df), "blocked": tp + fp, "tp": tp, "fp": fp, "fn": fn,
       "prevented": float(df.loc[df.outcome == "TP", "amt"].sum()), "missed": float(df.loc[df.outcome == "FN", "amt"].sum()),
       "precision": tp / (tp + fp), "recall": tp / (tp + fn),
       "start": str(df.trans_time.min())[:10], "end": str(df.trans_time.max())[:10]}
bh = df.groupby("hour").agg(b=("predicted_fraud", "sum"), f=("actual_fraud", "sum"))

def reasons(r):
    x = []
    if r.hour >= 23 or r.hour <= 5: x.append("night")
    if pd.isna(r.amt_ratio_to_prev_mean): x.append("newcard")
    elif r.amt_ratio_to_prev_mean >= 4: x.append("spike")
    if r.amt >= 500: x.append("high")
    if r.dist_km >= 80: x.append("far")
    if r.category in risky: x.append("riskycat")
    return x

keep = pd.concat([df[df.outcome != "TN"], df[df.outcome == "TN"].sample(800, random_state=42)]).sort_values("proba", ascending=False)
rows = [{"id": r.txn_id, "t": str(r.trans_time)[:19], "m": r.merchant.replace("fraud_", ""), "c": r.category,
         "a": round(float(r.amt), 2), "s": r.state, "h": int(r.hour),
         "r": None if pd.isna(r.amt_ratio_to_prev_mean) else round(float(r.amt_ratio_to_prev_mean), 2),
         "d": round(float(r.dist_km), 1), "p": int(r.risk_score), "o": r.outcome, "k": r.card_id,
         "y": int(r.actual_fraud), "x": reasons(r)} for r in keep.itertuples()]
out = ROOT / "web" / "data" / "data.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"kpi": kpi, "hours": {"blocked": bh.b.astype(int).tolist(), "fraud": bh.f.astype(int).tolist()},
                           "rows": rows, "thr": THR}, separators=(",", ":")), encoding="utf-8")
print(f"Saved {out} | {out.stat().st_size/1024:.0f} KB | rows {len(rows):,} | risky categories {sorted(risky)}")