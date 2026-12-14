import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dashboard_data" / "dashboard_test.parquet"
OUT = ROOT / "dashboard.html"
THRESHOLD = 0.3265

df = pd.read_parquet(SRC)
n = len(df)
tp, fp, fn = [int((df.outcome == k).sum()) for k in ("TP", "FP", "FN")]
kpi = {
    "total": n, "blocked": tp + fp, "tp": tp, "fp": fp, "fn": fn,
    "prevented": float(df.loc[df.outcome == "TP", "amt"].sum()),
    "missed": float(df.loc[df.outcome == "FN", "amt"].sum()),
    "precision": tp / (tp + fp), "recall": tp / (tp + fn),
    "start": str(df.trans_time.min())[:10], "end": str(df.trans_time.max())[:10],
}
by_hour = df.groupby("hour").agg(b=("predicted_fraud", "sum"), f=("actual_fraud", "sum"))
hours = {"blocked": by_hour.b.astype(int).tolist(), "fraud": by_hour.f.astype(int).tolist()}

# keep the file light: every TP/FP/FN + a random sample of approved (TN)
keep = pd.concat([df[df.outcome != "TN"], df[df.outcome == "TN"].sample(800, random_state=42)])
keep = keep.sort_values("proba", ascending=False)
rows = [{
    "id": r.txn_id, "t": str(r.trans_time)[:19], "m": r.merchant.replace("fraud_", ""),
    "c": r.category, "a": round(float(r.amt), 2), "s": r.state, "h": int(r.hour),
    "r": None if pd.isna(r.amt_ratio_to_prev_mean) else round(float(r.amt_ratio_to_prev_mean), 2),
    "d": round(float(r.dist_km), 1), "p": int(r.risk_score), "o": r.outcome,
    "k": r.card_id, "y": int(r.actual_fraud),
} for r in keep.itertuples()]

payload = json.dumps({"kpi": kpi, "hours": hours, "rows": rows, "thr": THRESHOLD}).replace("</", "<\\/")

HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Financial Transaction Fraud Detection</title>
<style>
:root{--bg:#0b1118;--panel:#101923;--line:#1f2c3a;--tx:#e6edf3;--mut:#7d8b99;--acc:#5eead4;--red:#f87171;--amb:#fbbf24;--grn:#34d399}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.45 Inter,system-ui,Segoe UI,sans-serif;display:flex;min-height:100vh}
aside{width:230px;background:#0d151e;border-right:1px solid var(--line);padding:20px 14px;position:sticky;top:0;height:100vh;flex-shrink:0}
.brand{font-weight:700;font-size:15px;line-height:1.2;margin-bottom:26px}.brand span{color:var(--acc)}
.nav{padding:9px 12px;border-radius:8px;color:var(--mut);margin-bottom:4px}.nav.on{background:#12342f;color:var(--acc)}
.sec{font-size:11px;letter-spacing:.12em;color:var(--mut);margin:18px 0 8px 4px;text-transform:uppercase}
.ok{position:absolute;bottom:20px;left:14px;right:14px;border:1px solid var(--line);border-radius:8px;padding:10px;color:var(--mut);font-size:12px}
.ok b{color:var(--grn)}
main{flex:1;padding:26px 30px;min-width:0}
h1{margin:0;font-size:28px}h1 small{font-size:11px;background:#12342f;color:var(--acc);padding:3px 8px;border-radius:99px;vertical-align:middle;margin-left:8px}
.sub{color:var(--mut);margin:4px 0 20px}
.grid{display:grid;gap:16px}.k4{grid-template-columns:repeat(4,1fr)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.card .l{color:var(--mut);font-size:13px}.card .v{font-size:30px;font-weight:700;margin:6px 0 2px}.card .n{color:var(--mut);font-size:12px}
.mid{grid-template-columns:2fr 1fr;margin-top:16px}
h3{margin:0 0 4px;font-size:16px}.hint{color:var(--mut);font-size:12px;margin-bottom:10px}
.leg{display:flex;gap:16px;font-size:12px;color:var(--mut);margin:6px 0}.leg i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}
.alert{display:flex;gap:12px;padding:12px 0;border-top:1px solid var(--line);cursor:pointer}
.score{min-width:46px;height:46px;border-radius:8px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-weight:700;font-size:18px}
.score small{font-size:9px;font-weight:400;opacity:.7}
.hi{background:#3b1d22;color:var(--red)}.md{background:#3a3016;color:var(--amb)}.lo{background:#12342f;color:var(--grn)}
.bot{grid-template-columns:2fr 1fr;margin-top:16px;align-items:start}
.bar{display:flex;gap:10px;margin:10px 0 12px;flex-wrap:wrap}
input,select{background:#0b1118;border:1px solid var(--line);color:var(--tx);border-radius:8px;padding:8px 10px;font:inherit}
input{flex:1;min-width:180px}
table{width:100%;border-collapse:collapse}th{color:var(--mut);font-weight:500;font-size:12px;text-align:left;padding:8px;border-bottom:1px solid var(--line)}
td{padding:9px 8px;border-bottom:1px solid var(--line);font-size:13px}tr.row{cursor:pointer}tr.row:hover,tr.sel{background:#14222f}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px}
.pill{padding:3px 9px;border-radius:6px;font-size:12px;white-space:nowrap}
.p-TP,.p-FP{background:#3b1d22;color:var(--red)}.p-FN{background:#3a3016;color:var(--amb)}.p-TN{background:#12342f;color:var(--grn)}
.big{border-radius:10px;padding:16px;margin:10px 0 14px}.big b{font-size:38px}
.kv{display:flex;justify-content:space-between;padding:6px 0;color:var(--mut)}.kv span:last-child{color:var(--tx);text-align:right}
.sig{padding:7px 0;border-top:1px solid var(--line)}
.foot{color:var(--mut);font-size:12px;margin-top:18px}
.live{margin-top:16px}.live .f{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.live label{font-size:12px;color:var(--mut);display:block;margin-bottom:3px}.live input,.live select{width:100%;min-width:0}
.btn{background:var(--acc);color:#04201c;border:0;border-radius:8px;padding:9px 16px;font:inherit;font-weight:600;cursor:pointer}
.btn.g{background:#14222f;color:var(--tx);border:1px solid var(--line)}
.lres{margin-top:14px;padding:14px;border-radius:10px;border:1px solid var(--line)}
@media(max-width:1000px){.k4,.mid,.bot{grid-template-columns:1fr}.live .f{grid-template-columns:1fr 1fr}aside{display:none}}
</style></head><body>
<aside><div class="brand"><span>▣</span> Financial Transaction<br>Fraud Detection</div>
<div class="sec">Monitoring</div><div class="nav on">Overview</div><div class="nav">Transactions</div>
<div class="ok"><b>●</b> Model loaded<br>Ensemble: 70% XGBoost + 30% HistGB<br>Threshold __THR__</div></aside>
<main>
<h1>Transaction Fraud Overview <small>TEST SET</small></h1>
<div class="sub" id="sub"></div>
<div class="grid k4" id="kpis"></div>
<div class="grid mid">
 <div class="card"><h3>Transaction risk trend</h3><div class="hint">Transactions by hour of day · test period</div>
  <div class="leg"><span><i style="background:#fbbf24"></i>Blocked by model</span><span><i style="background:#f87171"></i>Actual fraud</span></div>
  <svg id="chart" viewBox="0 0 760 250" width="100%"></svg></div>
 <div class="card"><h3>Priority alerts</h3><div class="hint">Highest risk blocked transactions</div><div id="alerts"></div></div>
</div>
<div class="grid bot">
 <div class="card"><h3>Transactions <span class="hint" id="cnt"></span></h3>
  <div class="bar"><input id="q" placeholder="Search transaction id, merchant or category">
   <select id="risk"><option value="all">Risk: all levels</option><option value="hi">High (80+)</option><option value="md">Elevated (33-79)</option><option value="lo">Low (&lt;33)</option></select>
   <select id="st"><option value="all">Status: all</option><option value="B">Blocked</option><option value="FN">Missed fraud</option><option value="TN">Approved</option></select></div>
  <table><thead><tr><th>Transaction</th><th>Merchant</th><th>Amount</th><th>Risk</th><th>Status</th><th>Time</th></tr></thead><tbody id="tb"></tbody></table>
  <div class="hint" style="margin-top:8px">Showing the 150 highest-risk matches from a sample of the test set (all blocked and missed cases + 800 approved).</div></div>
 <div class="card" id="det"></div>
</div>
<div class="card live"><h3>Live check</h3>
<div class="hint">Enter a new transaction and the real model (served by api.py) scores it now.</div>
<div class="bar"><button class="btn g" onclick="preset('night')">Night, large amount</button>
<button class="btn g" onclick="preset('day')">Daytime, usual amount</button>
<button class="btn g" onclick="preset('new')">New card</button></div>
<div class="f" id="lf"></div>
<div class="bar" style="margin-top:12px"><button class="btn" onclick="runLive()">Check transaction</button></div>
<div id="lres"></div></div>
<div class="foot">Simulated Sparkov data · IP, device and email are not part of the dataset · amounts in USD.</div>
</main>
<script>
const D=__DATA__;const K=D.kpi,R=D.rows;
const $=s=>document.querySelector(s),fm=n=>n.toLocaleString("en-US"),usd=n=>"$"+Math.round(n).toLocaleString("en-US");
const lvl=p=>p>=80?"hi":p>=33?"md":"lo";
const lab={TP:"Blocked",FP:"Blocked",FN:"Missed fraud",TN:"Approved"};
$("#sub").textContent=`${K.start} → ${K.end} · precision ${(K.precision*100).toFixed(1)}% · recall ${(K.recall*100).toFixed(1)}% · decision threshold ${D.thr}`;
$("#kpis").innerHTML=[
["Transactions",fm(K.total),"in the test period"],
["Blocked",fm(K.blocked),`${(K.blocked/K.total*100).toFixed(2)}% of total · ${fm(K.fp)} false alarms`],
["Fraud prevented",usd(K.prevented),`${fm(K.tp)} fraud cases caught`],
["Missed fraud",fm(K.fn),`${usd(K.missed)} not detected`]
].map(c=>`<div class="card"><div class="l">${c[0]}</div><div class="v">${c[1]}</div><div class="n">${c[2]}</div></div>`).join("");
// chart
(function(){const W=760,H=250,L=40,B=26,T=10,mx=Math.max(...D.hours.blocked,...D.hours.fraud)*1.1;
const x=i=>L+i*(W-L-10)/23,y=v=>T+(H-T-B)*(1-v/mx);let s="";
for(let g=0;g<=4;g++){const v=mx*g/4;s+=`<line x1="${L}" x2="${W-10}" y1="${y(v)}" y2="${y(v)}" stroke="#1f2c3a"/><text x="${L-6}" y="${y(v)+4}" fill="#7d8b99" font-size="10" text-anchor="end">${Math.round(v)}</text>`}
for(let i=0;i<24;i+=4)s+=`<text x="${x(i)}" y="${H-8}" fill="#7d8b99" font-size="10" text-anchor="middle">${String(i).padStart(2,"0")}:00</text>`;
const ln=(a,c)=>`<polyline fill="none" stroke="${c}" stroke-width="2" points="${a.map((v,i)=>x(i)+","+y(v)).join(" ")}"/>`;
$("#chart").innerHTML=s+ln(D.hours.blocked,"#fbbf24")+ln(D.hours.fraud,"#f87171")})();
// alerts
const sel=id=>{window.cur=id;draw();show(id)};
$("#alerts").innerHTML=R.filter(r=>r.o=="TP"||r.o=="FP").slice(0,5).map(r=>`<div class="alert" onclick="sel('${r.id}')"><div class="score ${lvl(r.p)}">${r.p}<small>/100</small></div><div><b>${r.c}</b> · ${usd(r.a)}<br><span class="hint">${r.m} · ${String(r.h).padStart(2,"0")}:00 · ${r.id}</span></div></div>`).join("");
function draw(){const q=$("#q").value.toLowerCase(),rk=$("#risk").value,st=$("#st").value;
const v=R.filter(r=>(rk=="all"||lvl(r.p)==rk)&&(st=="all"||(st=="B"?(r.o=="TP"||r.o=="FP"):r.o==st))&&(!q||(r.id+r.m+r.c).toLowerCase().includes(q)));
$("#cnt").textContent=`· ${fm(v.length)} in sample`;
$("#tb").innerHTML=v.slice(0,150).map(r=>`<tr class="row ${window.cur==r.id?"sel":""}" onclick="sel('${r.id}')"><td class="mono">${r.id}</td><td>${r.m}<br><span class="hint">${r.c}</span></td><td>${usd(r.a)}</td><td><b class="${lvl(r.p)}" style="background:none">${r.p}/100</b></td><td><span class="pill p-${r.o}">${lab[r.o]}</span></td><td class="mono">${r.t.slice(5,16)}</td></tr>`).join("")}
function show(id){const r=R.find(x=>x.id==id);if(!r)return;
const sg=[];if(r.h>=23||r.h<=5)sg.push("Night-time transaction (23:00-05:59)");
if(r.r===null)sg.push("New card, no purchase history");else if(r.r>=4)sg.push(`Amount is ${r.r}x the card's past average`);
if(r.a>=500)sg.push("High amount (500 USD or more)");if(!sg.length)sg.push("No notable signals");
$("#det").innerHTML=`<div class="mono" style="color:var(--mut)">${r.id} · card ····${r.k}</div>
<div class="big ${lvl(r.p)}"><b>${r.p}</b><span class="hint"> Risk / 100</span><br>${r.p>=80?"Critical risk":r.p>=33?"Elevated risk":"Low risk"} · <span class="pill p-${r.o}">${lab[r.o]}</span></div>
<div class="kv"><span>Amount</span><span>${usd(r.a)}</span></div><div class="kv"><span>Merchant</span><span>${r.m}</span></div>
<div class="kv"><span>Category</span><span>${r.c}</span></div><div class="kv"><span>Time</span><span>${r.t}</span></div>
<div class="kv"><span>Customer state</span><span>${r.s}</span></div>
<div class="kv"><span>Amount vs card average</span><span>${r.r===null?"new card":r.r+"x"}</span></div>
<div class="kv"><span>Customer-merchant distance</span><span>${r.d} km</span></div>
<div class="kv"><span>Actual label</span><span>${r.y?"Fraud":"Legitimate"}</span></div>
<div style="margin-top:14px"><b>Observed signals</b>${sg.map(s=>`<div class="sig">• ${s}</div>`).join("")}</div>`}
["q","risk","st"].forEach(i=>$("#"+i).addEventListener("input",draw));
draw();window.cur=R[0].id;show(R[0].id);draw();

// ---------- Live check ----------
const CATS=["grocery_pos","gas_transport","home","shopping_pos","kids_pets","shopping_net","entertainment","food_dining","personal_care","health_fitness","misc_pos","misc_net","grocery_net","travel"];
const DAYS=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"];
const FIELDS=[["amt","Amount ($)","number"],["category","Category","cat"],["hour","Hour (0-23)","number"],["day_of_week","Day of week","day"],
["prev_mean_amt","Card's past average ($) - empty = new card","number"],["time_since_prev_h","Hours since previous transaction","number"],
["age","Customer age","number"],["gender","Gender","gen"],["state","State (2 letters)","text"],["city_pop","City population","number"],
["lat","Customer lat","number"],["long","Customer long","number"],["merch_lat","Merchant lat","number"],["merch_long","Merchant long","number"]];
$("#lf").innerHTML=FIELDS.map(([k,l,t])=>{let i;
if(t=="cat")i=`<select id="f_${k}">${CATS.map(c=>`<option>${c}</option>`).join("")}</select>`;
else if(t=="day")i=`<select id="f_${k}">${DAYS.map((d,n)=>`<option value="${n}">${d}</option>`).join("")}</select>`;
else if(t=="gen")i=`<select id="f_${k}"><option>F</option><option>M</option></select>`;
else i=`<input id="f_${k}" type="${t}" step="any">`;
return `<div><label>${l}</label>${i}</div>`}).join("");
const PRE={
night:{amt:900,category:"shopping_net",hour:1,day_of_week:6,prev_mean_amt:60,time_since_prev_h:0.2,age:40,gender:"M",state:"NY",city_pop:120000,lat:40.7128,long:-74.006,merch_lat:41.0,merch_long:-74.5},
day:{amt:50,category:"grocery_pos",hour:14,day_of_week:2,prev_mean_amt:50,time_since_prev_h:18,age:36,gender:"F",state:"TX",city_pop:85000,lat:32.7767,long:-96.797,merch_lat:32.81,merch_long:-96.82},
new:{amt:320,category:"misc_net",hour:23,day_of_week:4,prev_mean_amt:"",time_since_prev_h:"",age:29,gender:"F",state:"CA",city_pop:250000,lat:34.0522,long:-118.2437,merch_lat:34.25,merch_long:-118.5}};
function preset(n){for(const k in PRE[n])$("#f_"+k).value=PRE[n][k]}
async function runLive(){
const num=k=>parseFloat($("#f_"+k).value),opt=k=>$("#f_"+k).value===""?null:parseFloat($("#f_"+k).value);
const body={amt:num("amt"),category:$("#f_category").value,hour:parseInt($("#f_hour").value),day_of_week:parseInt($("#f_day_of_week").value),
age:num("age"),gender:$("#f_gender").value,state:$("#f_state").value.toUpperCase(),city_pop:parseInt($("#f_city_pop").value),
lat:num("lat"),long:num("long"),merch_lat:num("merch_lat"),merch_long:num("merch_long"),
prev_mean_amt:opt("prev_mean_amt"),time_since_prev_h:opt("time_since_prev_h")};
const url=location.protocol.startsWith("http")?"/predict":"http://127.0.0.1:8000/predict";
try{const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
if(!r.ok){$("#lres").innerHTML=`<div class="lres p-FP">Input error (${r.status}): check that all fields are filled correctly.</div>`;return}
const j=await r.json();
$("#lres").innerHTML=`<div class="lres ${j.is_fraud?"hi":"lo"}"><b style="font-size:28px">${j.risk_score}/100</b> &nbsp; ${j.is_fraud?"Blocked - flagged as fraud":"Approved - low risk"}
<div class="hint">Model probability ${(j.probability*100).toFixed(2)}% · decision threshold ${j.threshold}</div></div>`}
catch(e){$("#lres").innerHTML=`<div class="lres p-FP">Cannot reach the API. Start it with: uvicorn api:app --reload</div>`}}
preset("night");
</script></body></html>"""

OUT.write_text(HTML.replace("__DATA__", payload).replace("__THR__", str(THRESHOLD)), encoding="utf-8")
print(f"Saved: {OUT} | size {OUT.stat().st_size/1024/1024:.1f} MB | rows embedded: {len(rows):,}")
print(f"KPIs -> blocked {kpi['blocked']:,} | TP {tp:,} | FP {fp:,} | FN {fn:,}")