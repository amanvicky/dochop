"use strict";
const STOP=new Set("a an the and or of to in on for with by is are was were be been being what which who whom whose when where why how did does do done at from as it its this that these those i you he she they we".split(" "));
const $=id=>document.getElementById(id);
const SAMPLE={
"mira-chen.md":"Mira Chen is a robotics engineer from Pune. In 2016 she founded Northwind Labs with two college friends, after leaving a warehouse automation job.\n\nBefore Northwind Labs, Mira Chen published work on low-cost lidar calibration. Her calibration rig cost under 40000 rupees and was adopted by three university labs.\n\nMira Chen still mentors robotics teams in Pune and judges the annual Robofest competition.",
"northwind.md":"Northwind Labs builds warehouse robots that move crates in fulfilment centres. Its first product, the Kite trolley, shipped in 2018.\n\nIn 2021 Northwind Labs was acquired by Helios Systems for 240 million dollars. The Pune team stayed on and grew to 180 engineers.\n\nNorthwind Labs robots now run in 14 warehouses across India and Southeast Asia.",
"helios.md":"Helios Systems is a logistics software company headquartered in Bengaluru. Its chief executive is Arjun Mehta, who joined in 2019.\n\nHelios Systems reported revenue of 900 million dollars in 2025, with warehouse automation as its fastest growing segment.\n\nThe Helios Systems board approved a new research centre in Hyderabad in March 2026.",
"arjun-mehta.md":"Arjun Mehta studied mechanical engineering at IIT Bombay and later worked on supply chain software in Singapore.\n\nAs chief executive of Helios Systems, Arjun Mehta pushed the company into warehouse robotics through acquisitions.\n\nArjun Mehta is a trustee of the Mehta Foundation, which funds girls in STEM programmes.",
"kavya-rao.md":"Kavya Rao is a marine biologist studying coral restoration near Lakshadweep. She leads the Reefline Project, started in 2020.\n\nThe Reefline Project plants heat-resistant coral fragments on steel frames. Survival rates reached 68 percent in the 2024 survey.\n\nKavya Rao received the Ocean Keeper award in 2025 for community-led reef monitoring.",
"reefline.md":"The Reefline Project is funded by the Blue Carbon Trust, which also supports mangrove planting in Odisha.\n\nReefline Project frames are built by fishing cooperatives in Kavaratti, creating seasonal jobs for 90 families.\n\nIn 2026 the Reefline Project expanded to a second site near Minicoy with 1200 new frames.",
"blue-carbon.md":"The Blue Carbon Trust is chaired by former banker Sana Iqbal. It manages 60 million dollars of climate grants.\n\nBlue Carbon Trust grants require open data: every funded project publishes survey results each quarter.\n\nSana Iqbal previously led green bonds at a Mumbai bank before founding the trust in 2019.",
"sana-iqbal.md":"Sana Iqbal grew up in Kochi and studied economics at Delhi University. She writes a column on climate finance.\n\nBefore the Blue Carbon Trust, Sana Iqbal structured India's first municipal green bond in 2017.",
"distractors.md":"Warehouse automation spending rose across Asia in 2025 as fulfilment centres added robots and software.\n\nCoral reefs support a quarter of marine species, yet cover less than one percent of the ocean floor.\n\nPune is known for engineering colleges, monsoon treks, and a growing startup scene in Hinjewadi.\n\nLogistics software firms compete on route planning, warehouse tools, and delivery tracking."};
const SAMPLE_QS=["Who chairs the trust that funds Kavya Rao's reef project?",
"Who is the chief executive of the company that acquired the company Mira Chen founded?",
"How much revenue did the acquirer of Northwind Labs report in 2025?",
"Where did the founder of the Blue Carbon Trust study economics?"];

let corpus={}; try{corpus=JSON.parse(localStorage.getItem("dochop-corpus")||"{}")}catch(e){corpus={}}
if(!Object.keys(corpus).length)corpus={...SAMPLE};
let lastResult=null;

function settings(){return{chunk:+$("set-chunk").value||700,threshold:+$("set-threshold").value||0.12,
  terms:+$("set-terms").value||8,stop:$("set-stop").checked}}
function tokens(text){const out=(text.toLowerCase().match(/[a-z0-9][a-z0-9\-']*/g)||[]);
  return settings().stop?out.filter(t=>!STOP.has(t)):out}
function chunkText(text,max){const out=[];
  for(const p of text.split(/\n\s*\n/).map(s=>s.trim()).filter(Boolean)){
    if(p.length<=max){out.push(p);continue}
    let buf="";for(const s of p.split(/(?<=[.!?])\s+/)){
      if(buf.length+s.length>max&&buf){out.push(buf);buf=s}else buf=(buf+" "+s).trim()}
    if(buf)out.push(buf)}
  return out}
function buildIndex(){const t0=performance.now(),passages=[],df=new Map();let id=0;
  for(const[doc,text]of Object.entries(corpus)){
    chunkText(text,settings().chunk).forEach((chunk,idx)=>{
      const tf=new Map();for(const t of tokens(chunk))tf.set(t,(tf.get(t)||0)+1);
      for(const t of tf.keys())df.set(t,(df.get(t)||0)+1);
      passages.push({id:id++,doc,idx,text:chunk,tf,len:Math.max(1,[...tf.values()].reduce((a,b)=>a+b,0))})})}
  const avg=passages.length?passages.reduce((a,p)=>a+p.len,0)/passages.length:1;
  return{passages,df,avg,ms:performance.now()-t0,
    idf:t=>{const d=df.get(t)||0;return d?Math.log(1+(passages.length-d+0.5)/(d+0.5)):0}}}
function bm25(index,qTerms,exclude,limit){const q=new Map();
  for(const t of qTerms)q.set(t,(q.get(t)||0)+1);const scored=[];
  for(const p of index.passages){if(exclude.has(p.id))continue;let s=0;
    for(const[t,qc]of q){const f=p.tf.get(t)||0;if(!f)continue;
      s+=index.idf(t)*(f*2.5/(f+1.5*(0.25+0.75*p.len/Math.max(1,index.avg))))*(1+0.1*(qc-1))}
    if(s>0)scored.push([s,p])}
  return scored.sort((a,b)=>b[0]-a[0]).slice(0,limit)}
const ENTITY=/\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z][a-z]{2,}|[A-Z]{2,})\b/g;
const NUMBER=/\b\d[\d,]*\.?\d*\s*(?:%|million|billion|crore|lakh|km|kg|years?|months?)?\b/g;
function decision(qTerms,p,selTexts){const ptoks=new Set(p.tf.keys());
  const cover=[...new Set(qTerms)].filter(t=>ptoks.has(t)).length/Math.max(1,new Set(qTerms).size);
  const entities=new Set((p.text.match(ENTITY)||[]).map(e=>e.toLowerCase()));
  const numbers=p.text.match(NUMBER)||[];
  const seen=new Set();for(const t of selTexts)for(const x of tokens(t))seen.add(x);
  const novel=[...ptoks].filter(t=>!seen.has(t)).length/Math.max(1,ptoks.size);
  let bridge=0;if(selTexts.length){const se=new Set();
    for(const t of selTexts)for(const e of(t.match(ENTITY)||[]))se.add(e.toLowerCase());
    bridge=[...entities].some(e=>se.has(e))?1:0}
  const parts={coverage:+cover.toFixed(3),entities:Math.min(1,entities.size/4),
    numbers:Math.min(1,numbers.length/2),novelty:+novel.toFixed(3),bridge};
  const rel=(cover>0||bridge)?1:0.25;
  return{score:+(0.50*cover+0.08*parts.entities+0.05*parts.numbers+0.15*novel*rel+0.22*bridge).toFixed(4),parts}}
function activated(index,p,qSet,limit){const et=new Set();
  for(const e of(p.text.match(ENTITY)||[]))for(const t of tokens(e))et.add(t);
  return[...p.tf.entries()].filter(([t])=>!qSet.has(t)&&t.length>=3&&!/^\d+$/.test(t))
    .map(([t,f])=>[(et.has(t)?3:1)*index.idf(t)*(1+Math.log(f)),t])
    .sort((a,b)=>b[0]-a[0]).slice(0,limit).map(x=>x[1])}
function ask(index,question,rounds,topk){const q=tokens(question),pool=new Map(),visited=new Set(),timeline=[];
  const consider=(cands,rnd,via)=>{const fresh=[];
    for(const[bm,p]of cands){if(visited.has(p.id))continue;visited.add(p.id);
      const sel=[...pool.values()].filter(e=>e.selected).map(e=>e.text);
      const d=decision(q,p,sel);
      const e={id:p.id,doc:p.doc,idx:p.idx,text:p.text,bm25:+bm.toFixed(3),decision:d.score,
        parts:d.parts,round:rnd,via,selected:false,activated:[]};
      pool.set(p.id,e);fresh.push(e)}
    timeline.push({round:rnd,via,candidates:fresh.length});return fresh};
  consider(bm25(index,q,new Set(),60),0,"question");
  for(let rnd=1;rnd<=rounds;rnd++){
    const ranked=[...pool.values()].sort((a,b)=>(b.decision+0.05*b.bm25)-(a.decision+0.05*a.bm25));
    let seeds=ranked.filter(e=>e.decision>=settings().threshold).slice(0,5);
    if(!seeds.length)seeds=ranked.slice(0,3);
    seeds.forEach(e=>e.selected=true);let got=0;
    for(const e of seeds){const p=index.passages.find(x=>x.id===e.id);
      e.activated=activated(index,p,new Set(q),settings().terms);
      if(e.activated.length)got+=consider(bm25(index,e.activated,visited,25),rnd,
        `terms from ${e.doc}#${e.idx}: ${e.activated.slice(0,4).join(", ")}`).length}
    if(!got)break}
  const maxBm=Math.max(1,...[...pool.values()].map(e=>e.bm25));
  const evidence=[],remaining=[...pool.values()];
  while(remaining.length&&evidence.length<topk){
    const sel=evidence.map(e=>e.text);
    for(const e of remaining){const p=index.passages.find(x=>x.id===e.id);
      const d=decision(q,p,sel);e.decision=d.score;e.parts=d.parts;
      e.final=+(0.62*d.score+0.38*(e.bm25/maxBm)).toFixed(4)}
    remaining.sort((a,b)=>b.final-a.final);
    const best=remaining.shift();best.selected=true;evidence.push(best)}
  return{question,evidence,timeline,poolSize:pool.size}}
function bm25Only(index,question,topk){return bm25(index,tokens(question),new Set(),topk)
  .map(([bm,p])=>({id:p.id,doc:p.doc,idx:p.idx,text:p.text,bm25:+bm.toFixed(3),round:0,via:"question"}))}
function answerDraft(r){const q=new Set(tokens(r.question));
  return r.evidence.slice(0,6).map(e=>{
    const sents=e.text.replace(/\n/g," ").split(/(?<=[.!?])\s+/);
    const best=sents.sort((a,b)=>([...q].filter(t=>tokens(b).includes(t)).length)-
      ([...q].filter(t=>tokens(a).includes(t)).length))[0];
    return `${best.trim()} [${e.doc}#${e.idx}]`}).join("\n")}
function toMarkdown(r){let out=`# DocHop evidence pack\n\n**Question:** ${r.question}\n\n## Answer draft (extractive, cited)\n\n${answerDraft(r)}\n\n## Evidence chain\n`;
  for(const e of r.evidence)out+=`\n### [${e.doc}#${e.idx}] hop ${e.round} · decision ${e.decision} · BM25 ${e.bm25}\n_via ${e.via}_\n\n${e.text}\n`;
  return out}
function el(tag,text,cls){const n=document.createElement(tag);if(text!=null)n.textContent=text;
  if(cls)n.className=cls;return n}
function render(r,index){lastResult=r;
  $("run-stats").textContent=`pool ${r.poolSize} passages · index ${index.passages.length} passages / ${index.df.size} terms in ${index.ms.toFixed(1)} ms`;
  const tl=$("timeline");tl.replaceChildren();
  for(const t of r.timeline){const li=el("li");li.append(el("b",`Round ${t.round}`),
    document.createTextNode(` — ${t.candidates} new candidates via ${t.via}`));tl.append(li)}
  const docs=new Set(r.evidence.map(e=>e.doc));
  const cov=Math.min(100,Math.round(100*r.evidence.reduce((a,e)=>a+e.decision,0)/Math.max(1,r.evidence.length)*1.6));
  $("coverage-bar").style.width=cov+"%";
  $("coverage-label").textContent=`evidence strength ${cov}% · ${docs.size} documents · ${Math.max(...r.evidence.map(e=>e.round),0)} hops beyond the question`;
  $("answer").textContent=answerDraft(r);
  const ev=$("evidence");ev.replaceChildren();
  for(const e of r.evidence){const card=el("div",null,"card");card.id="card-"+e.id;
    const h=el("h3",`[${e.doc}#${e.idx}]`);
    const badges=el("div");
    for(const b of[`hop ${e.round}`,`decision ${e.decision}`,`BM25 ${e.bm25}`])badges.append(el("span",b,"badge"));
    card.append(h,badges,el("p",e.text),
      el("p",`via ${e.via}`+(e.activated.length?` · activated: ${e.activated.join(", ")}`:""),"parts"),
      el("p",Object.entries(e.parts).map(([k,v])=>`${k} ${v}`).join(" · "),"parts"));
    ev.append(card)}
  renderGraph(r)}
function renderGraph(r){const g=$("graph");g.replaceChildren();
  const W=560,rowH=44,H=Math.max(160,(r.evidence.length+1)*rowH);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.setAttribute("width","100%");
  const node=(x,y,label,cls,id)=>{const c=document.createElementNS(svg.namespaceURI,"circle");
    c.setAttribute("cx",x);c.setAttribute("cy",y);c.setAttribute("r",7);
    c.setAttribute("fill",cls==="term"?"#ffb454":"#5fd0c5");c.style.cursor="pointer";
    const t=document.createElementNS(svg.namespaceURI,"text");
    t.setAttribute("x",x+12);t.setAttribute("y",y+4);t.textContent=label;
    if(cls)t.setAttribute("class",cls);
    if(id!=null)c.addEventListener("click",()=>{document.querySelectorAll(".card").forEach(c2=>c2.classList.remove("hl"));
      const card=$("card-"+id);if(card){card.classList.add("hl");card.scrollIntoView({behavior:"smooth",block:"center"})}});
    svg.append(c,t);return[x,y]};
  const line=(a,b)=>{const l=document.createElementNS(svg.namespaceURI,"line");
    l.setAttribute("x1",a[0]);l.setAttribute("y1",a[1]);l.setAttribute("x2",b[0]);l.setAttribute("y2",b[1]);
    l.setAttribute("stroke","#28324a");svg.prepend(l)};
  const q=node(30,30,"question");
  r.evidence.forEach((e,i)=>{const y=70+i*rowH;
    const p=node(190,y,`${e.doc}#${e.idx} (hop ${e.round})`,null,e.id);
    line(q,p);
    e.activated.slice(0,2).forEach((t,j)=>{const tn=node(400,y+j*16-6,t,"term");line(p,tn)})});
  g.append(svg)}
function run(){const index=buildIndex();
  const r=ask(index,$("question").value.trim(),+$("rounds").value,+$("topk").value);
  render(r,index);
  const u=new URL(location.href);u.searchParams.set("q",$("question").value);
  u.searchParams.set("rounds",$("rounds").value);history.replaceState(null,"",u)}
function renderCorpus(){const index=buildIndex();
  const bytes=new Blob([JSON.stringify(corpus)]).size;
  const stats=$("corpus-stats");stats.replaceChildren();
  for(const[v,l]of[[Object.keys(corpus).length,"documents"],[index.passages.length,"passages"],
    [index.df.size,"terms"],[(bytes/1024).toFixed(1)+" KB","corpus size"],[index.ms.toFixed(1)+" ms","index time"]]){
    const s=el("div",null,"stat");s.append(el("b",String(v)),el("span",l));stats.append(s)}
  const list=$("doc-list");list.replaceChildren();
  for(const name of Object.keys(corpus)){const li=el("li");
    li.append(el("span",`${name} (${corpus[name].length} chars)`));
    const del=el("button","Remove");del.addEventListener("click",()=>{
      delete corpus[name];save();renderCorpus()});
    li.append(del);list.append(li)}}
function save(){try{localStorage.setItem("dochop-corpus",JSON.stringify(corpus))}catch(e){}}
document.querySelectorAll(".tab").forEach(b=>b.addEventListener("click",()=>{
  document.querySelectorAll(".tab").forEach(x=>x.classList.toggle("active",x===b));
  document.querySelectorAll(".view").forEach(v=>v.classList.add("hidden"));
  $("view-"+b.dataset.view).classList.remove("hidden");
  if(b.dataset.view==="corpus")renderCorpus()}));
for(const q of SAMPLE_QS){const b=el("button",q);b.addEventListener("click",()=>{$("question").value=q;run()});
  $("sample-qs").append(b)}
$("rounds").addEventListener("input",()=>$("rounds-v").textContent=$("rounds").value);
$("topk").addEventListener("input",()=>$("topk-v").textContent=$("topk").value);
$("run").addEventListener("click",run);
$("question").addEventListener("keydown",e=>{if(e.key==="Enter")run()});
$("load-sample").addEventListener("click",()=>{corpus={...SAMPLE};save();renderCorpus()});
$("clear-corpus").addEventListener("click",()=>{corpus={};save();renderCorpus()});
$("add-doc").addEventListener("click",()=>{const name=$("new-name").value.trim()||"untitled.md";
  if($("new-text").value.trim()){corpus[name]=$("new-text").value;save();renderCorpus()}});
$("upload").addEventListener("change",async e=>{for(const f of e.target.files){
  const text=await f.text();
  if(f.name.endsWith(".json")){try{const j=JSON.parse(text);
    if(Array.isArray(j))j.forEach((d,i)=>corpus[`${f.name}#${i}`]=String(d.text||d));
    else Object.assign(corpus,j);continue}catch(err){}}
  corpus[f.name]=text}save();renderCorpus()});
$("copy-md").addEventListener("click",()=>lastResult&&navigator.clipboard.writeText(toMarkdown(lastResult)));
$("copy-json").addEventListener("click",()=>lastResult&&navigator.clipboard.writeText(JSON.stringify(lastResult,null,2)));
$("share").addEventListener("click",()=>navigator.clipboard.writeText(location.href));
$("dl-md").addEventListener("click",()=>{if(!lastResult)return;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([toMarkdown(lastResult)],{type:"text/markdown"}));
  a.download="dochop-evidence.md";a.click()});
$("run-compare").addEventListener("click",()=>{const index=buildIndex(),q=$("question").value;
  const b=bm25Only(index,q,+$("topk").value),d=ask(index,q,+$("rounds").value,+$("topk").value).evidence;
  const out=$("compare-out");out.replaceChildren();
  const table=el("table");const head=el("tr");
  for(const h of["","BM25 only","DocHop"])head.append(el("th",h));table.append(head);
  const rows=[["documents found",new Set(b.map(e=>e.doc)).size,new Set(d.map(e=>e.doc)).size],
    ["passages",b.length,d.length],
    ["hops used",0,Math.max(...d.map(e=>e.round),0)],
    ["docs",[...new Set(b.map(e=>e.doc))].join(", "),[...new Set(d.map(e=>e.doc))].join(", ")]];
  for(const r of rows){const tr=el("tr");r.forEach(c=>tr.append(el("td",String(c))));table.append(tr)}
  out.append(table)});
const params=new URLSearchParams(location.search);
if(params.get("q"))$("question").value=params.get("q");
if(params.get("rounds")){$("rounds").value=params.get("rounds");$("rounds-v").textContent=params.get("rounds")}
run();
