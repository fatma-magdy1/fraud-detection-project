import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Page Configuration ----------
st.set_page_config(
    page_title="نظام كشف الاحتيال المالي | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_ensemble_pipeline.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "phase6_final_test_metrics.json"

LOG_COLS = [
    "amt",
    "prev_mean_amt",
    "time_since_prev_h",
    "amt_ratio_to_prev_mean",
    "city_pop",
    "dist_km",
]

CATEGORIES = [
    "grocery_pos",
    "gas_transport",
    "home",
    "shopping_pos",
    "kids_pets",
    "shopping_net",
    "entertainment",
    "food_dining",
    "personal_care",
    "health_fitness",
    "misc_pos",
    "misc_net",
    "grocery_net",
    "travel",
]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

US_STATES = [
    "TX", "NY", "PA", "CA", "OH", "MI", "IL", "FL", "MO", "MN",
    "IN", "VA", "NC", "WI", "GA", "AL", "KY", "NJ", "AR", "OK",
    "IA", "SC", "LA", "MD", "KS", "MS", "NE", "WV", "OR", "WA",
    "CO", "TN", "MA", "MT", "AZ", "UT", "NM", "SD", "ND", "VT",
    "WY", "ME", "NH", "ID", "CT", "NV", "DC", "HI", "AK", "RI", "DE",
]


@st.cache_resource
def load_bundle():
    artifact = joblib.load(MODEL_PATH)
    metrics = {}
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return artifact, metrics


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return float(2 * r * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def build_feature_row(raw_inputs: dict, raw_features: list) -> pd.DataFrame:
    row = {}
    for col in raw_features:
        row[col] = raw_inputs.get(col, np.nan)

    df = pd.DataFrame([row])

    # Derived features matching training pipeline identically
    df["is_new_card"] = df["prev_mean_amt"].isnull().astype(int)
    df["amt_diff_from_prev_mean"] = df["amt"] - df["prev_mean_amt"].fillna(df["amt"])

    if "hour" in df.columns:
        df["is_night"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)

    if {"lat", "long", "merch_lat", "merch_long"}.issubset(df.columns):
        df["dist_km"] = haversine_km(
            df["lat"].iloc[0],
            df["long"].iloc[0],
            df["merch_lat"].iloc[0],
            df["merch_long"].iloc[0],
        )

    for c in LOG_COLS:
        if c in df.columns:
            df[c] = np.log1p(np.maximum(df[c], 0))

    return df


# ---------- Load Model ----------
if not MODEL_PATH.exists():
    st.error(f"ملف النموذج غير موجود في المسار: `{MODEL_PATH}`.\nيرجى تشغيل `python src/13_phase6_final_test.py` أولًا.")
    st.stop()

artifact, test_metrics = load_bundle()
pre = artifact["preprocessor"]
xgb_model = artifact["xgb_model"]
hgb_model = artifact["hgb_model"]
w_xgb = artifact["weights"]["xgb"]
w_hgb = artifact["weights"]["hist_gb"]
threshold = artifact["threshold"]
raw_features = artifact["raw_features"]

# ---------- Sidebar: Model Info & Test Metrics ----------
with st.sidebar:
    st.header("🛡️ معلومات النموذج المعتمد")
    st.markdown(
        f"""
        - **الخوارزمية:** Ensemble (`70% XGBoost` + `30% HistGB`)
        - **عتبة القرار (Threshold):** `{threshold}`
        - **عدد الميزات الخام:** `{len(raw_features)}` ميزة
        """
    )

    if test_metrics:
        st.divider()
        st.subheader("📊 نتائج الاختبار النهائية (Test Set)")
        c1, c2 = st.columns(2)
        c1.metric("PR-AUC", f"{test_metrics.get('PR-AUC', 0) * 100:.2f}%")
        c2.metric("ROC-AUC", f"{test_metrics.get('ROC-AUC', 0) * 100:.2f}%")
        c3, c4 = st.columns(2)
        c3.metric("Precision", f"{test_metrics.get('Precision', 0) * 100:.2f}%")
        c4.metric("Recall", f"{test_metrics.get('Recall', 0) * 100:.2f}%")
        st.metric("F1-Score", f"{test_metrics.get('F1-Score', 0) * 100:.2f}%")

    st.divider()
    custom_thr = st.slider(
        "تعديل عتبة الحساسية (اختياري للمحاكاة)",
        min_value=0.05,
        max_value=0.95,
        value=float(threshold),
        step=0.01,
        help="تقليل العتبة يزيد من اكتشاف الاحتيال (Recall)، وزيادتها تقلل الإنذارات الكاذبة (Precision).",
    )

# ---------- Main Title ----------
st.title("🛡️ نظام الكشف الذكي عن الاحتيال في المعاملات المالية")
st.caption("نموذج تعلم آلي مدمج (XGBoost + HistGradientBoosting) مبني على التحليل السلوكي والزمني والجغرافي بدون تسريب بيانات.")

# ---------- Quick Presets ----------
st.subheader("⚡ أمثلة جاهزة للتجربة السريعة")
if "preset" not in st.session_state:
    st.session_state.preset = "legit"

p1, p2, p3 = st.columns(3)
if p1.button("✅ معاملة سليمة معتادة", use_container_width=True):
    st.session_state.preset = "legit"
if p2.button("🚨 معاملة احتيال مشتبه بها", use_container_width=True):
    st.session_state.preset = "fraud"
if p3.button("🆕 معاملة لبطاقة جديدة", use_container_width=True):
    st.session_state.preset = "new_card"

presets = {
    "legit": {
        "amt": 48.50,
        "category": "grocery_pos",
        "hour": 14,
        "day_of_week": "Wednesday",
        "is_new_card": False,
        "prev_tx_count": 42,
        "prev_mean_amt": 52.00,
        "time_since_prev_h": 18.5,
        "age": 36,
        "gender": "F",
        "state": "TX",
        "city_pop": 85000,
        "lat": 32.7767,
        "long": -96.7970,
        "merch_lat": 32.8100,
        "merch_long": -96.8200,
    },
    "fraud": {
        "amt": 985.00,
        "category": "shopping_net",
        "hour": 2,
        "day_of_week": "Sunday",
        "is_new_card": False,
        "prev_tx_count": 35,
        "prev_mean_amt": 64.00,
        "time_since_prev_h": 0.15,
        "age": 44,
        "gender": "M",
        "state": "NY",
        "city_pop": 120000,
        "lat": 40.7128,
        "long": -74.0060,
        "merch_lat": 41.6500,
        "merch_long": -75.2000,
    },
    "new_card": {
        "amt": 320.00,
        "category": "misc_net",
        "hour": 23,
        "day_of_week": "Friday",
        "is_new_card": True,
        "prev_tx_count": 0,
        "prev_mean_amt": 0.0,
        "time_since_prev_h": 0.0,
        "age": 29,
        "gender": "F",
        "state": "CA",
        "city_pop": 250000,
        "lat": 34.0522,
        "long": -118.2437,
        "merch_lat": 34.2500,
        "merch_long": -118.5000,
    },
}

cur = presets[st.session_state.preset]

# ---------- Input Form ----------
st.divider()
with st.form("transaction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 💳 تفاصيل المعاملة")
        amt = st.number_input("مبلغ المعاملة ($)", min_value=0.01, max_value=50000.0, value=float(cur["amt"]), step=5.0)
        category = st.selectbox("تصنيف التاجر (Category)", CATEGORIES, index=CATEGORIES.index(cur["category"]))
        hour = st.slider("ساعة المعاملة (0 - 23)", min_value=0, max_value=23, value=int(cur["hour"]))
        day_of_week = st.selectbox("يوم الأسبوع", DAYS, index=DAYS.index(cur["day_of_week"]))

    with col2:
        st.markdown("#### 📈 السجل السلوكي للبطاقة")
        is_new_card = st.checkbox("بطاقة جديدة (بدون معاملات سابقة)", value=bool(cur["is_new_card"]))
        prev_tx_count = st.number_input(
            "عدد المعاملات السابقة للبطاقة",
            min_value=0,
            max_value=10000,
            value=int(cur["prev_tx_count"]),
            disabled=is_new_card,
        )
        prev_mean_amt = st.number_input(
            "متوسط مبالغ المعاملات السابقة ($)",
            min_value=0.0,
            max_value=20000.0,
            value=float(cur["prev_mean_amt"]),
            step=5.0,
            disabled=is_new_card,
        )
        time_since_prev_h = st.number_input(
            "الوقت منذ آخر معاملة (بالساعات)",
            min_value=0.0,
            max_value=5000.0,
            value=float(cur["time_since_prev_h"]),
            step=0.5,
            disabled=is_new_card,
        )

    with col3:
        st.markdown("#### 📍 بيانات العميل والموقع الجغرافي")
        c_sub1, c_sub2 = st.columns(2)
        age = c_sub1.number_input("عمر العميل", min_value=18, max_value=100, value=int(cur["age"]))
        gender = c_sub2.selectbox("النوع", ["F", "M"], index=0 if cur["gender"] == "F" else 1)

        c_sub3, c_sub4 = st.columns(2)
        state = c_sub3.selectbox("الولاية (State)", US_STATES, index=US_STATES.index(cur["state"]))
        city_pop = c_sub4.number_input("تعداد سكان المدينة", min_value=100, max_value=10000000, value=int(cur["city_pop"]), step=1000)

        g1, g2 = st.columns(2)
        lat = g1.number_input("خط عرض العميل (lat)", value=float(cur["lat"]), format="%.4f")
        long = g2.number_input("خط طول العميل (long)", value=float(cur["long"]), format="%.4f")

        g3, g4 = st.columns(2)
        merch_lat = g3.number_input("خط عرض التاجر (merch_lat)", value=float(cur["merch_lat"]), format="%.4f")
        merch_long = g4.number_input("خط طول التاجر (merch_long)", value=float(cur["merch_long"]), format="%.4f")

    submitted = st.form_submit_button("🔍 فحص المعاملة الآن", type="primary", use_container_width=True)

# ---------- Prediction & Explanation ----------
if submitted:
    if is_new_card or prev_tx_count == 0 or prev_mean_amt <= 0:
        clean_prev_tx = 0
        clean_prev_mean = np.nan
        clean_time_prev = np.nan
        amt_ratio = np.nan
    else:
        clean_prev_tx = int(prev_tx_count)
        clean_prev_mean = float(prev_mean_amt)
        clean_time_prev = float(time_since_prev_h)
        amt_ratio = float(amt) / clean_prev_mean

    is_weekend = 1 if day_of_week in ["Saturday", "Sunday"] else 0

    raw_inputs = {
        "amt": float(amt),
        "category": category,
        "hour": int(hour),
    "day_of_week": DAYS.index(day_of_week),
        "is_weekend": is_weekend,
        "prev_tx_count": clean_prev_tx,
        "prev_mean_amt": clean_prev_mean,
        "time_since_prev_h": clean_time_prev,
        "amt_ratio_to_prev_mean": amt_ratio,
        "age": int(age),
        "gender": gender,
        "state": state,
        "city_pop": int(city_pop),
        "lat": float(lat),
        "long": float(long),
        "merch_lat": float(merch_lat),
        "merch_long": float(merch_long),
    }

    feature_df = build_feature_row(raw_inputs, raw_features)
    X_mat = pre.transform(feature_df)

    p_xgb = float(xgb_model.predict_proba(X_mat)[:, 1][0])
    p_hgb = float(hgb_model.predict_proba(X_mat)[:, 1][0])
    p_final = w_xgb * p_xgb + w_hgb * p_hgb
    is_fraud_pred = p_final >= custom_thr

    st.divider()
    st.subheader("📋 نتيجة التحليل والتنبؤ")

    res_col1, res_col2 = st.columns([1.2, 1])

    with res_col1:
        if is_fraud_pred:
            st.error(f"### 🚨 تنبيه: معاملة احتيالية محتملة (Fraud)\nنسبة الخطر: **{p_final * 100:.2f}%** (تجاوزت العتبة `{custom_thr:.2f}`)")
        else:
            st.success(f"### ✅ معاملة سليمة (Legitimate)\nنسبة الخطر: **{p_final * 100:.2f}%** (أقل من العتبة `{custom_thr:.2f}`)")

        st.progress(min(max(p_final, 0.0), 1.0))

        m1, m2, m3 = st.columns(3)
        m1.metric("الاحتمالية المدمجة (Ensemble)", f"{p_final * 100:.2f}%")
        m2.metric("توقع XGBoost (70%)", f"{p_xgb * 100:.2f}%")
        m3.metric("توقع HistGB (30%)", f"{p_hgb * 100:.2f}%")

    with res_col2:
        dist_km = haversine_km(lat, long, merch_lat, merch_long)
        ratio_text = f"{amt_ratio:.2f}x من المعتاد" if not np.isnan(amt_ratio) else "بطاقة جديدة (لا يوجد سجل)"
        night_text = "نعم (فترة ليلية عالية الخطورة)" if (hour >= 23 or hour <= 5) else "لا (فترة نهارية/مسائية)"

        st.markdown("#### 🔎 مؤشرات المخاطر المستخرجة للمعاملة")
        st.info(
            f"""
            - **نسبة المبلغ لمتوسط العميل:** `{ratio_text}`
            - **المسافة بين العميل والتاجر:** `{dist_km:.1f} كم`
            - **توقيت ليلي (11 م - 5 ص):** `{night_text}`
            - **حالة البطاقة:** `{'بطاقة جديدة' if np.isnan(clean_prev_mean) else f'بطاقة نشطة ({clean_prev_tx} معاملة سابقة)'}`
            """
        )