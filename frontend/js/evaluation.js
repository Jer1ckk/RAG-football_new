// Evaluation page: renders /api/eval/results (written by evaluation/run_eval.py).

const MAIN_METHODS = new Set(["tfidf", "bm25", "vector", "hybrid"]);
const NAMES = { tfidf: "TF-IDF", bm25: "BM25", vector: "Vector", hybrid: "Hybrid" };
const LOWER_IS_BETTER = new Set(["ms/query"]);
const NO_HIGHLIGHT = new Set(["judged@10"]);

const label = (method) =>
  method.split("+").map((part) => NAMES[part] ?? part.replace("-nostem", " (no stemming)").replace(/^(\w+)/, (m) => NAMES[m] ?? m)).join(" + ");

function renderTable(table, rows, columns) {
  const best = {};
  for (const col of columns.slice(1)) {
    if (NO_HIGHLIGHT.has(col)) continue;
    // Compare the four main methods only; variants are shown for reference.
    const values = rows.filter((r) => MAIN_METHODS.has(r.method)).map((r) => r[col]);
    best[col] = LOWER_IS_BETTER.has(col) ? Math.min(...values) : Math.max(...values);
  }
  const thead = document.createElement("thead");
  const head = document.createElement("tr");
  for (const col of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = col === "method" ? "Method" : col;
    head.append(th);
  }
  thead.append(head);
  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    if (!MAIN_METHODS.has(r.method)) tr.className = "variant";
    for (const col of columns) {
      const td = document.createElement(col === "method" ? "th" : "td");
      if (col === "method") { td.scope = "row"; td.textContent = label(r.method); }
      else {
        td.textContent = col === "ms/query" ? r[col].toFixed(1) : r[col].toFixed(3);
        if (MAIN_METHODS.has(r.method) && r[col] === best[col]) td.classList.add("best");
      }
      tr.append(td);
    }
    tbody.append(tr);
  }
  table.replaceChildren(thead, tbody);
}

try {
  const response = await fetch("/api/eval/results");
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
  const results = data.results;
  const columns = Object.keys(results[0]);
  renderTable(document.getElementById("main-table"), results, columns);
  if (data.by_type) renderTable(document.getElementById("type-table"), data.by_type, Object.keys(data.by_type[0]));

  const main = results.filter((r) => MAIN_METHODS.has(r.method)).sort((a, b) => b["nDCG@10"] - a["nDCG@10"]);
  const [first, second] = main;
  document.getElementById("summary").textContent =
    `${label(first.method)} ranks best, with nDCG@10 of ${first["nDCG@10"].toFixed(3)}, ahead of ` +
    `${label(second.method)} at ${second["nDCG@10"].toFixed(3)}. ` +
    `Lowest of the four main methods: ${label(main.at(-1).method)} at ${main.at(-1)["nDCG@10"].toFixed(3)}.`;
} catch (error) {
  document.getElementById("summary").textContent = `${error.message}.`;
}
