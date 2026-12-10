const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const LABEL = {tfidf: "TF-IDF", bm25: "BM25", lsa: "LSA", hybrid: "Hybrid"};
const SAMPLES = [
  "Darcy refuses to dance with Elizabeth",
  "Mr Collins admires Lady Catherine",
  "Jane falls ill in the rain",
];
let method = "bm25";

function chips(box, items, active, onPick) {
  box.innerHTML = "";
  items.forEach((it) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = it.label;
    b.setAttribute("aria-pressed", it.value === active ? "true" : "false");
    b.onclick = () => onPick(it.value);
    box.appendChild(b);
  });
}

function renderMethods() {
  chips($("methods"), Object.keys(LABEL).map((k) => ({label: LABEL[k], value: k})), method, (v) => {
    method = v; renderMethods(); run();
  });
}

function highlight(text, terms) {
  let html = esc(text);
  terms.slice().sort((a, b) => b.length - a.length).forEach((t) => {
    if (!t) return;
    html = html.replace(new RegExp("\\b(" + t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")\\b", "gi"), "<mark>$1</mark>");
  });
  return html;
}

async function run() {
  const q = $("q").value.trim();
  if (!q) { $("out").innerHTML = '<p class="muted">Type a query first.</p>'; return; }
  $("out").innerHTML = '<p class="muted">Searching...</p>';
  const r = await fetch(`/api/search?q=${encodeURIComponent(q)}&method=${method}&top=8`);
  const d = await r.json();
  if (!d.hits.length) {
    $("out").innerHTML = `<p class="muted">${LABEL[method]} found nothing for that query. Try different words, or another ranker.</p>`;
    return;
  }
  const top = d.hits[0].score || 1;
  $("out").innerHTML = `<p class="muted" style="margin-top:14px">${LABEL[method]}: ${d.count} passages with a non-zero score, top 8 shown. Passage ids are fixed, so you can compare the same id across rankers.</p>` +
    d.hits.map((h, i) => `
      <div class="hit">
        <div class="h"><b>#${i + 1}</b><span>passage ${h.doc}</span><span>score ${h.score}</span>
          ${h.matched.length ? `<span>matched: ${h.matched.map(esc).join(", ")}</span>` : ""}</div>
        <div class="bar"><i style="width:${Math.max(4, Math.round((h.score / top) * 100))}%"></i></div>
        <p>${highlight(h.text, h.matched)}</p>
      </div>`).join("");
}

async function bench() {
  const d = await (await fetch("/api/benchmark")).json();
  const rows = Object.entries(d.methods);
  const best = {};
  ["ndcg", "mrr", "recall"].forEach((k) => {
    best[k] = Math.max(...rows.map(([, v]) => v[k]));
  });
  $("bench").innerHTML = `<table>
    <thead><tr><th>ranker</th><th>nDCG@10</th><th>MRR@10</th><th>recall@10</th><th>best on</th></tr></thead>
    <tbody>${rows.map(([k, v]) => `<tr>
      <td class="name">${LABEL[k]}</td>
      <td class="${v.ndcg === best.ndcg ? "best" : ""}">${v.ndcg.toFixed(3)}</td>
      <td class="${v.mrr === best.mrr ? "best" : ""}">${v.mrr.toFixed(3)}</td>
      <td class="${v.recall === best.recall ? "best" : ""}">${v.recall.toFixed(3)}</td>
      <td>${d.wins[k]} / ${d.queries} queries</td>
    </tr>`).join("")}</tbody></table>
    <p class="muted" style="margin-top:10px">Best value in each metric column is marked. "Best on" counts the queries where that ranker had the highest nDCG@10 (ties counted for both).</p>`;
}

async function meta() {
  const d = await (await fetch("/api/status")).json();
  $("dims").textContent = d.lsa_dims;
}

chips($("samples"), SAMPLES.map((s) => ({label: s.length > 34 ? s.slice(0, 32) + "..." : s, value: s})), null, (v) => {
  $("q").value = v; run();
});
renderMethods();
$("go").onclick = run;
$("q").onkeydown = (e) => { if (e.key === "Enter") run(); };
meta(); bench(); run();
