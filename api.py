from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
art = joblib.load(ROOT / "models" / "fraud_ensemble_pipeline.joblib")

LOG_COLS = ["amt", "prev_mean_amt", "time_since_prev_h",
            "amt_ratio_to_prev_mean", "city_pop", "dist_km"]

app = FastAPI(title="Fraud Detection API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Txn(BaseModel):
    amt: float = Field(gt=0)
    category: str
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)          # 0 = Monday (same as training)
    age: float
    gender: str
    state: str
    city_pop: int = Field(ge=0)
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    prev_mean_amt: float | None = None            # None = new card, no history
    time_since_prev_h: float | None = None


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def build_row(t: Txn) -> pd.DataFrame:
    """Same recipe as prepare_enhanced() in 13_phase6_final_test.py."""
    prev = np.nan if t.prev_mean_amt in (None, 0) else float(t.prev_mean_amt)
    gap = np.nan if t.time_since_prev_h is None or np.isnan(prev) else float(t.time_since_prev_h)
    ratio = np.nan if np.isnan(prev) else t.amt / prev
    df = pd.DataFrame([{
        "amt": t.amt, "category": t.category, "hour": t.hour,
        "day_of_week": t.day_of_week, "prev_mean_amt": prev,
        "time_since_prev_h": gap, "amt_ratio_to_prev_mean": ratio,
        "age": t.age, "gender": t.gender, "state": t.state, "city_pop": t.city_pop,
        "lat": t.lat, "long": t.long, "merch_lat": t.merch_lat, "merch_long": t.merch_long,
    }])
    df["is_new_card"] = df["prev_mean_amt"].isnull().astype(int)
    df["amt_diff_from_prev_mean"] = df["amt"] - df["prev_mean_amt"].fillna(df["amt"])
    df["is_night"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)
    df["dist_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    for c in LOG_COLS:
        df[c] = np.log1p(np.maximum(df[c], 0))
    return df


def score(df: pd.DataFrame) -> float:
    # column order must match what the preprocessor was fitted on
    cols = art["cat_cols"] + art["num_cols"]
    df = df[[c for c in cols if c in df.columns]] if False else df
    X = art["preprocessor"].transform(df)
    w = art["weights"]
    return float(w["xgb"] * art["xgb_model"].predict_proba(X)[:, 1][0]
                 + w["hist_gb"] * art["hgb_model"].predict_proba(X)[:, 1][0])


@app.get("/health")
def health():
    return {"status": "ok", "threshold": art["threshold"], "weights": art["weights"]}


@app.post("/predict")
def predict(t: Txn):
    p = score(build_row(t))
    return {"probability": p, "risk_score": round(p * 100),
            "is_fraud": p >= art["threshold"], "threshold": art["threshold"]}


WEB = ROOT / "web"


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


# keep last: serves css/, js/, data/ (API routes above are matched first)
app.mount("/", StaticFiles(directory=WEB), name="web")