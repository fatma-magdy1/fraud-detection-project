import base64, hashlib, json, re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fraud Detection Console", page_icon="🛡️", layout="wide")
st.markdown("""<style>
[data-testid="stAppDeployButton"],.stAppDeployButton{display:none!important}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.4rem;max-width:1320px}
[data-testid="stSidebar"]{background:#0d151e;border-right:1px solid #1f2c3a}
[data-testid="stMetric"]{background:#101923;border:1px solid #1f2c3a;border-radius:12px;padding:14px 18px}
[data-testid="stMetricValue"]{font-size:1.9rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:12px}
button[kind="primary"]{color:#04201c!important;font-weight:600}
h1{font-size:2rem!important;padding-bottom:0!important}
.sub{color:#7d8b99;margin:-4px 0 18px;font-size:14px}
.chip{display:inline-block;background:#14222f;border:1px solid #1f2c3a;border-radius:99px;padding:2px 10px;font-size:12px;margin:2px 4px 2px 0;white-space:nowrap}
.alert{display:flex;align-items:center;gap:12px;background:#0d151e;border:1px solid #1f2c3a;border-radius:10px;padding:9px 12px;margin-bottom:8px}
.alert .t{flex:1;min-width:0;line-height:1.3}.alert small{color:#7d8b99}
.score{min-width:46px;height:38px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-weight:700}
.panel{background:#101923;border:1px solid #1f2c3a;border-radius:12px;padding:16px;text-align:center}
.kv{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #1b2836;text-align:left}.kv span:first-child{color:#7d8b99}
</style>""", unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dashboard_data" / "dashboard_test.parquet"
MODEL = ROOT / "models" / "fraud_ensemble_pipeline.joblib"
STATUS = ROOT / "dashboard_data" / "card_status.json"      # released cards are saved here
THR = 0.3265

REASONS = {  # key: (icon, label, description)
    "night": ("🌙", "Night-time purchase", "Between 23:00 and 05:59"),
    "spike": ("📈", "Amount spike", "4x or more above the card's average"),
    "high": ("💰", "High amount", "$500 or more"),
    "newcard": ("🆕", "New card", "No purchase history to compare with"),
    "far": ("📍", "Far from customer", "Merchant is 80+ km from the customer"),
    "riskycat": ("⚠️", "Risky category", "One of the 3 categories with the highest fraud rate"),
}
ICON = {"grocery_pos": "🛒", "gas_transport": "⛽", "home": "🏠", "shopping_pos": "🛍️", "kids_pets": "🧸",
        "shopping_net": "💻", "entertainment": "🎬", "food_dining": "🍽️", "personal_care": "💄",
        "health_fitness": "💪", "misc_pos": "📦", "misc_net": "🌐", "grocery_net": "🥦", "travel": "✈️"}
LABEL = {"TP": "🔴 Blocked (fraud caught)", "FP": "🟠 Blocked (false alarm)",
         "FN": "⚫ Missed fraud", "TN": "🟢 Approved"}
LVL_COLOR = lambda p: "#f87171" if p >= 80 else "#fbbf24" if p >= 33 else "#34d399"
LVL_BG = {"#f87171": "#3b1d22", "#fbbf24": "#3a3016", "#34d399": "#12342f"}


def header(title, sub=""):
    st.markdown(f"<h1>{title}</h1><div class='sub'>{sub}</div>", unsafe_allow_html=True)


def badge(p):
    c = LVL_COLOR(p)
    return f'<div class="score" style="background:{LVL_BG[c]};color:{c}">{p}</div>'


def kv(a, b):
    return f'<div class="kv"><span>{a}</span><span>{b}</span></div>'


# ---------------------------------------------------------------- data / model
@st.cache_data
def load():
    df = pd.read_parquet(DATA)
    df["merchant"] = df["merchant"].str.replace("fraud_", "", regex=False)
    df["status"] = df["outcome"].map(LABEL)
    risky = set(df.groupby("category").actual_fraud.mean().nlargest(3).index)
    return df, risky


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


df, RISKY = load()


def why(r):
    x = []
    if r.hour >= 23 or r.hour <= 5: x.append("night")
    if pd.isna(r.amt_ratio_to_prev_mean): x.append("newcard")
    elif r.amt_ratio_to_prev_mean >= 4: x.append("spike")
    if r.amt >= 500: x.append("high")
    if r.dist_km >= 80: x.append("far")
    if r.category in RISKY: x.append("riskycat")
    return x


@st.cache_data
def blocked_df():
    b = df[df.predicted_fraud == 1].copy()
    b["reasons"] = b.apply(why, axis=1)
    return b


def chips(keys):
    return "".join(f'<span class="chip" title="{REASONS[k][2]}">{REASONS[k][0]} {REASONS[k][1]}</span>' for k in keys) \
        or '<span style="color:#7d8b99;font-size:13px">No notable signals</span>'


def status_load():
    try: return json.loads(STATUS.read_text())
    except Exception: return {}


def toggle_card(k, released):
    s = status_load()
    s[k] = "R" if released else "B"
    STATUS.write_text(json.dumps(s))


# ---------------------------------------------------------------- dynamic images (SVG -> data URI)
def img(svg, **style):
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    st_ = ";".join(f"{k.replace('_', '-')}:{v}" for k, v in style.items())
    return f'<img src="{uri}" style="{st_}">'


def hue(s): return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 360


def avatar(name, size=40):
    h = hue(name)
    ini = "".join(w[0] for w in re.sub("[^A-Za-z ]", "", name).split()[:2]).upper() or "?"
    return img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
               f'<stop offset="0" stop-color="hsl({h},65%,52%)"/><stop offset="1" stop-color="hsl({(h + 50) % 360},65%,32%)"/></linearGradient></defs>'
               f'<rect width="40" height="40" rx="10" fill="url(#g)"/><text x="20" y="26" text-anchor="middle" font-size="15" font-weight="700" '
               f'fill="#fff" font-family="Arial">{ini}</text></svg>', width=f"{size}px", height=f"{size}px", vertical_align="middle")


def gauge(p):
    a = np.pi * (1 - p / 100); x, y = 60 + 50 * np.cos(a), 60 - 50 * np.sin(a); c = LVL_COLOR(p)
    return img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 70"><path d="M10 60A50 50 0 0 1 110 60" fill="none" stroke="#2a3a4a" stroke-width="10" stroke-linecap="round"/>'
               f'<path d="M10 60A50 50 0 0 1 {x:.1f} {y:.1f}" fill="none" stroke="{c}" stroke-width="10" stroke-linecap="round"/>'
               f'<text x="60" y="58" text-anchor="middle" font-size="22" font-weight="700" fill="{c}" font-family="Arial">{p}</text></svg>', width="170px")


def card_img(k, released):
    h = hue(k); c1, c2 = ("#2b6b57", "#12342f") if released else (f"hsl({h},45%,30%)", "#1a1226")
    tag, tc = ("RELEASED", "#34d399") if released else ("BLOCKED", "#f87171")
    return img(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 170 100"><defs><linearGradient id="c" x1="0" y1="0" x2="1" y2="1">'
               f'<stop offset="0" stop-color="{c1}"/><stop offset="1" stop-color="{c2}"/></linearGradient></defs><rect width="170" height="100" rx="12" fill="url(#c)"/>'
               f'<rect x="14" y="20" width="26" height="19" rx="4" fill="#fbbf24" opacity=".85"/>'
               f'<text x="14" y="70" fill="#e6edf3" font-size="14" font-family="monospace" letter-spacing="2">**** {k}</text>'
               f'<text x="14" y="88" fill="{tc}" font-size="10" font-weight="700" font-family="Arial">{tag}</text></svg>', width="100%", max_width="200px")


# ---------------------------------------------------------------- pages
def overview():
    header("🛡️ Transaction Fraud Overview",
           f"Test set (simulated) · {df.trans_time.min():%Y-%m-%d} → {df.trans_time.max():%Y-%m-%d} · decision threshold {THR}")
    tp, fp, fn = [int((df.outcome == k).sum()) for k in ("TP", "FP", "FN")]
    k = st.columns(4)
    k[0].metric("Transactions", f"{len(df):,}")
    k[1].metric("Blocked", f"{tp + fp:,}", f"{fp:,} false alarms", delta_color="off")
    k[2].metric("Fraud prevented", f"${df.loc[df.outcome == 'TP', 'amt'].sum():,.0f}", f"{tp:,} cases caught", delta_color="off")
    k[3].metric("Missed fraud", f"{fn:,}", f"${df.loc[df.outcome == 'FN', 'amt'].sum():,.0f} not detected", delta_color="inverse")
    st.write("")
    l, r = st.columns([2, 1])
    with l, st.container(border=True):
        st.markdown("**Risk trend by hour of day**")
        h = df.groupby("hour").agg(blocked=("predicted_fraud", "sum"), actual_fraud=("actual_fraud", "sum"))
        h.columns = ["Blocked by model", "Actual fraud"]
        st.line_chart(h, color=["#fbbf24", "#f87171"], height=320)
    with r, st.container(border=True):
        st.markdown("**Priority alerts**")
        for _, x in blocked_df().sort_values("proba", ascending=False).head(6).iterrows():
            st.markdown(f'<div class="alert">{avatar(x.merchant, 40)}<div class="t"><b>{ICON.get(x.category, "")} {x.category}</b> · ${x.amt:,.2f}'
                        f'<br><small>{x.merchant} · {int(x.hour):02d}:00</small></div>{badge(int(x.risk_score))}</div>', unsafe_allow_html=True)


def transactions():
    header("🧾 Transactions", "Filter, search and click a row to see why it was flagged")
    with st.container(border=True):
        f = st.columns([1.3, 1.3, 1.3, 2])
        pick = f[0].multiselect("Status", list(LABEL.values()), default=[LABEL["TP"], LABEL["FP"], LABEL["FN"]])
        cats = f[1].multiselect("Category", sorted(df.category.unique()))
        mn = f[2].slider("Min risk score", 0, 100, 0)
        q = f[3].text_input("Search (TXN id or merchant)")
    v = df[df.status.isin(pick) & (df.risk_score >= mn)]
    if cats: v = v[v.category.isin(cats)]
    if q: v = v[v.txn_id.str.lower().str.contains(q.lower()) | v.merchant.str.lower().str.contains(q.lower())]
    v = v.sort_values("proba", ascending=False).head(500)
    l, r = st.columns([2, 1])
    with l:
        st.caption(f"{len(v):,} shown (max 500)")
        ev = st.dataframe(
            v[["txn_id", "trans_time", "merchant", "category", "amt", "risk_score", "status"]], hide_index=True,
            on_select="rerun", selection_mode="single-row", height=520,
            column_config={"txn_id": "Transaction", "trans_time": st.column_config.DatetimeColumn("Time", format="YYYY-MM-DD HH:mm"),
                           "merchant": "Merchant", "category": "Category", "amt": st.column_config.NumberColumn("Amount", format="$%.2f"),
                           "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"), "status": "Status"})
    with r:
        rows = ev.selection.rows
        if not rows:
            st.info("Select a row to see its details."); return
        x = v.iloc[rows[0]]
        ratio = "new card" if pd.isna(x.amt_ratio_to_prev_mean) else f"{x.amt_ratio_to_prev_mean:.2f}x"
        st.markdown(
            f'<div class="panel"><div style="display:flex;align-items:center;gap:12px;text-align:left">{avatar(x.merchant, 52)}'
            f'<div><b>{x.merchant}</b><br><small style="color:#7d8b99">{x.txn_id} · card ····{x.card_id}</small></div></div>'
            f'<div style="margin:6px 0 10px">{gauge(int(x.risk_score))}<br>{x.status}</div>'
            + kv("Amount", f"${x.amt:,.2f}") + kv("Category", f"{ICON.get(x.category, '')} {x.category}") + kv("Time", str(x.trans_time)[:16])
            + kv("State", x.state) + kv("Vs card average", ratio) + kv("Distance", f"{x.dist_km:.1f} km")
            + kv("Actual label", "Fraud" if x.actual_fraud == 1 else "Legitimate")
            + f'<div style="text-align:left;margin-top:12px"><b>Why flagged</b><br>{chips(why(x))}</div></div>', unsafe_allow_html=True)


def blocked():
    header("⛔ Blocked cards", "Blocked transactions grouped by card (last 4 digits). Release or re-block a card; choices are saved in dashboard_data/card_status.json")
    b = blocked_df(); S = status_load()
    g = b.groupby("card_id").agg(n=("amt", "size"), total=("amt", "sum"), peak=("risk_score", "max"),
                                 reasons=("reasons", lambda s: [k for k, _ in pd.Series([i for l in s for i in l]).value_counts().head(3).items()])
                                 ).reset_index().sort_values("peak", ascending=False)
    rel = int(sum(S.get(k) == "R" for k in g.card_id))
    m = st.columns(4)
    m[0].metric("Cards with blocks", f"{len(g):,}"); m[1].metric("Still blocked", f"{len(g) - rel:,}")
    m[2].metric("Released", f"{rel:,}"); m[3].metric("Amount held", f"${g.total.sum():,.0f}")
    c = st.columns([2, 1])
    q = c[0].text_input("Search card digits"); sel = c[1].selectbox("Show", ["All", "Blocked", "Released"])
    if q: g = g[g.card_id.str.contains(q)]
    if sel != "All": g = g[g.card_id.map(lambda k: (S.get(k) == "R") == (sel == "Released"))]
    st.caption(f"Showing {min(len(g), 60)} of {len(g)}")
    cols = st.columns(3)
    for i, x in enumerate(g.head(60).itertuples()):
        released = S.get(x.card_id) == "R"
        with cols[i % 3].container(border=True):
            st.markdown(card_img(x.card_id, released), unsafe_allow_html=True)
            st.markdown(f"**{x.n} blocked** · ${x.total:,.0f} · peak {x.peak}/100")
            st.markdown(chips(x.reasons), unsafe_allow_html=True)
            st.button("Block again" if released else "Release card", key=f"b_{x.card_id}",
                      on_click=toggle_card, args=(x.card_id, not released), type="secondary" if released else "primary")


def reasons_page():
    header("🔎 Ban reasons", "Signals found on blocked transactions. <b>Hit rate</b> = share of those blocks that were real fraud.")
    b = blocked_df(); out = []
    for k in REASONS:
        s = b[b.reasons.map(lambda l: k in l)]
        out.append((k, len(s), (s.outcome == "TP").mean() if len(s) else 0))
    mx = max(n for _, n, _ in out) or 1
    for k, n, hit in sorted(out, key=lambda t: -t[1]):
        with st.container(border=True):
            c = st.columns([0.5, 3, 1.2])
            c[0].markdown(f"<div style='font-size:30px;text-align:center'>{REASONS[k][0]}</div>", unsafe_allow_html=True)
            c[1].markdown(f"**{REASONS[k][1]}** · {REASONS[k][2]}"); c[1].progress(n / mx)
            c[2].markdown(f"**{n:,}** blocked  \nhit rate {hit * 100:.0f}%")
    st.caption("Reasons are rule-based explanations computed from the transaction, not the model's internal reasoning.")


PRE = {
    "night": dict(amt=900.0, category="shopping_net", hour=1, day_of_week=6, prev_mean_amt=60.0, time_since_prev_h=0.2, age=40, gender="M", state="NY", city_pop=120000, lat=40.7128, long=-74.006, merch_lat=41.0, merch_long=-74.5),
    "day": dict(amt=50.0, category="grocery_pos", hour=14, day_of_week=2, prev_mean_amt=50.0, time_since_prev_h=18.0, age=36, gender="F", state="TX", city_pop=85000, lat=32.7767, long=-96.797, merch_lat=32.81, merch_long=-96.82),
    "new": dict(amt=320.0, category="misc_net", hour=23, day_of_week=4, prev_mean_amt=0.0, time_since_prev_h=0.0, age=29, gender="F", state="CA", city_pop=250000, lat=34.0522, long=-118.2437, merch_lat=34.25, merch_long=-118.5),
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def preset(n):
    for k, v in PRE[n].items(): st.session_state["f_" + k] = v


def hav(a, b, c, d):
    p1, p2 = np.radians(a), np.radians(c)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(d - b) / 2) ** 2
    return 2 * 6371.0 * np.arctan2(np.sqrt(h), np.sqrt(1 - h))


def live_score(t):
    art = load_model()
    prev = np.nan if not t["prev_mean_amt"] else float(t["prev_mean_amt"])
    gap = np.nan if np.isnan(prev) else float(t["time_since_prev_h"])
    d = pd.DataFrame([{**{k: t[k] for k in ("amt", "category", "hour", "day_of_week", "age", "gender", "state", "city_pop", "lat", "long", "merch_lat", "merch_long")},
                       "prev_mean_amt": prev, "time_since_prev_h": gap, "amt_ratio_to_prev_mean": np.nan if np.isnan(prev) else t["amt"] / prev}])
    d["is_new_card"] = d["prev_mean_amt"].isnull().astype(int)
    d["amt_diff_from_prev_mean"] = d["amt"] - d["prev_mean_amt"].fillna(d["amt"])
    d["is_night"] = ((d["hour"] >= 23) | (d["hour"] <= 5)).astype(int)
    d["dist_km"] = hav(d["lat"], d["long"], d["merch_lat"], d["merch_long"])
    for c in ["amt", "prev_mean_amt", "time_since_prev_h", "amt_ratio_to_prev_mean", "city_pop", "dist_km"]:
        d[c] = np.log1p(np.maximum(d[c], 0))
    X = art["preprocessor"].transform(d); w = art["weights"]
    return float(w["xgb"] * art["xgb_model"].predict_proba(X)[:, 1][0] + w["hist_gb"] * art["hgb_model"].predict_proba(X)[:, 1][0]), art["threshold"]


def live():
    header("⚡ Live check", "The real model scores a new transaction. Past average = 0 means a new card with no history.")
    if "f_amt" not in st.session_state: preset("night")
    b = st.columns(3)
    for col, (n, t) in zip(b, [("night", "Night, large amount"), ("day", "Daytime, usual amount"), ("new", "New card")]):
        col.button(t, on_click=preset, args=(n,))
    c = st.columns(4); t = {}
    t["amt"] = c[0].number_input("Amount ($)", min_value=0.01, step=10.0, key="f_amt")
    t["category"] = c[1].selectbox("Category", list(ICON), key="f_category")
    t["hour"] = c[2].number_input("Hour (0-23)", 0, 23, step=1, key="f_hour")
    t["day_of_week"] = c[3].selectbox("Day of week", range(7), format_func=lambda i: DAYS[i], key="f_day_of_week")
    t["prev_mean_amt"] = c[0].number_input("Card's past average ($)", min_value=0.0, step=10.0, key="f_prev_mean_amt")
    t["time_since_prev_h"] = c[1].number_input("Hours since previous txn", min_value=0.0, step=1.0, key="f_time_since_prev_h")
    t["age"] = c[2].number_input("Customer age", 18, 100, step=1, key="f_age")
    t["gender"] = c[3].selectbox("Gender", ["F", "M"], key="f_gender")
    t["state"] = c[0].text_input("State (2 letters)", key="f_state").upper()
    t["city_pop"] = c[1].number_input("City population", min_value=0, step=1000, key="f_city_pop")
    t["lat"] = c[2].number_input("Customer lat", format="%.4f", key="f_lat"); t["long"] = c[3].number_input("Customer long", format="%.4f", key="f_long")
    t["merch_lat"] = c[0].number_input("Merchant lat", format="%.4f", key="f_merch_lat"); t["merch_long"] = c[1].number_input("Merchant long", format="%.4f", key="f_merch_long")
    if st.button("Check transaction", type="primary"):
        p, thr = live_score(t); s = round(p * 100)
        a, b2 = st.columns([1, 3])
        a.markdown(gauge(s), unsafe_allow_html=True)
        (b2.error if p >= thr else b2.success)(f"{'⛔ Blocked - flagged as fraud' if p >= thr else '✅ Approved - low risk'}  \nProbability {p * 100:.2f}% · threshold {thr}")


# ---------------------------------------------------------------- nav
PAGES = {"📊 Overview": overview, "🧾 Transactions": transactions, "⛔ Blocked cards": blocked, "🔎 Ban reasons": reasons_page, "⚡ Live check": live}
with st.sidebar:
    st.markdown("### 🛡️ Fraud Detection Console")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider(); st.caption("Model: 70% XGBoost + 30% HistGB")
PAGES[page]()
st.caption("Data: simulated Sparkov test set. IP, device and email are not part of the dataset.")