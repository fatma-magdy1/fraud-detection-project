let D;
function go(){const n=location.hash.replace("#/","")||"overview";document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("on",a.dataset.p==n));(P[n]||P.overview)()}
fetch("data/data.json").then(r=>r.json()).then(d=>{D=d;go()}).catch(()=>{$("#view").innerHTML='<div class="card">Cannot load data/data.json. Run: python src/dashboard/17_export_web_data.py</div>'});
addEventListener("hashchange",go);