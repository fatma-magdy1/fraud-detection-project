const $=(s,e=document)=>e.querySelector(s),fm=n=>n.toLocaleString("en-US"),usd=n=>"$"+Math.round(n).toLocaleString("en-US");
const lvl=p=>p>=80?"hi":p>=33?"md":"lo",COL={hi:"#f87171",md:"#fbbf24",lo:"#34d399"};
const lab={TP:"Blocked",FP:"Blocked",FN:"Missed fraud",TN:"Approved"};
const REASONS={night:["🌙","Night-time purchase","Between 23:00 and 05:59"],spike:["📈","Amount spike","4x or more above the card's average"],
high:["💰","High amount","$500 or more"],newcard:["🆕","New card","No purchase history to compare with"],
far:["📍","Far from customer","Merchant is 80+ km from the customer"],riskycat:["⚠️","Risky category","One of the 3 categories with the highest fraud rate"]};
const ICON={grocery_pos:"🛒",gas_transport:"⛽",home:"🏠",shopping_pos:"🛍️",kids_pets:"🧸",shopping_net:"💻",entertainment:"🎬",food_dining:"🍽️",personal_care:"💄",health_fitness:"💪",misc_pos:"📦",misc_net:"🌐",grocery_net:"🥦",travel:"✈️"};
const hash=s=>[...s].reduce((a,c)=>(a*31+c.charCodeAt(0))>>>0,7);
// ----- dynamic images (generated from the data, no image files needed) -----
function avatar(name,size=38){const h=hash(name)%360,i=name.replace(/[^A-Za-z ]/g,"").split(" ").filter(Boolean).slice(0,2).map(w=>w[0]).join("").toUpperCase()||"?";
return `<svg width="${size}" height="${size}" viewBox="0 0 40 40" style="flex:none"><defs><linearGradient id="a${h}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${h} 65% 52%)"/><stop offset="1" stop-color="hsl(${(h+50)%360} 65% 32%)"/></linearGradient></defs><rect width="40" height="40" rx="10" fill="url(#a${h})"/><text x="20" y="26" text-anchor="middle" font-size="15" font-weight="700" fill="#fff">${i}</text></svg>`}
function gauge(p){const a=Math.PI*(1-p/100),x=60+50*Math.cos(a),y=60-50*Math.sin(a),c=COL[lvl(p)];
return `<svg viewBox="0 0 120 70" width="150"><path d="M10 60A50 50 0 0 1 110 60" fill="none" stroke="#1f2c3a" stroke-width="10" stroke-linecap="round"/><path d="M10 60A50 50 0 0 1 ${x} ${y}" fill="none" stroke="${c}" stroke-width="10" stroke-linecap="round"/><text x="60" y="58" text-anchor="middle" font-size="22" font-weight="700" fill="${c}">${p}</text></svg>`}
function cardImg(k,st){const h=hash(k)%360,b=st=="R";
return `<svg viewBox="0 0 170 100" width="100%" style="max-width:170px"><defs><linearGradient id="c${h}${st}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${b?"#2b6b57":`hsl(${h} 45% 30%)`}"/><stop offset="1" stop-color="${b?"#12342f":"#1a1226"}"/></linearGradient></defs><rect width="170" height="100" rx="12" fill="url(#c${h}${st})"/><rect x="14" y="20" width="26" height="19" rx="4" fill="#fbbf24" opacity=".85"/><text x="14" y="70" fill="#e6edf3" font-size="14" font-family="monospace" letter-spacing="2">•••• ${k}</text><text x="14" y="88" fill="${b?"#34d399":"#f87171"}" font-size="10" font-weight="700">${b?"RELEASED":"⛔ BLOCKED"}</text></svg>`}
const chips=x=>x.map(k=>`<span class="chip" title="${REASONS[k][2]}">${REASONS[k][0]} ${REASONS[k][1]}</span>`).join("")||'<span class="hint">No notable signals</span>';
const store={all(){try{return JSON.parse(localStorage.cardStatus||"{}")}catch{return{}}},set(k,v){const s=this.all();s[k]=v;localStorage.cardStatus=JSON.stringify(s)}};