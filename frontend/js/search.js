// Search page: talks to /api/search and /api/index/stats.

const form = document.getElementById("search-form");
const input = document.getElementById("q");
const recency = document.getElementById("recency");
const statusEl = document.getElementById("status");
const list = document.getElementById("results");
const empty = document.getElementById("empty");
const template = document.getElementById("result-template");

const METHOD_NAMES = { hybrid: "Hybrid", bm25: "BM25", tfidf: "TF-IDF", vector: "Vector" };
// What each method's score means, shown under the bar.
const SCORE_LABELS = {
  hybrid: "Reciprocal rank fusion score",
  bm25: "BM25 score",
  tfidf: "Cosine similarity (TF-IDF)",
  vector: "Cosine similarity (embeddings)",
};
let controller = null;

function selectedMethod() {
  return form.ownerDocument.querySelector('input[name="method"]:checked').value;
}

function formatDate(iso) {
  if (!iso) return "No date";
  return new Date(iso + "Z").toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

function setStatus(text, isError = false) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", isError);
}

function render(data) {
  list.replaceChildren();
  list.classList.remove("fresh");
  const results = data.results;
  if (results.length === 0) {
    list.hidden = true;
    setStatus(`No articles match “${data.query}” with ${METHOD_NAMES[data.method]}. Try other words or switch to Vector, which matches by meaning.`);
    return;
  }
  const top = Math.max(...results.map((r) => r.score)) || 1;
  for (const r of results) {
    const node = template.content.cloneNode(true);
    node.querySelector(".rank").textContent = r.rank;
    const link = node.querySelector(".title a");
    link.textContent = r.title;
    link.href = r.url;
    node.querySelector(".source").textContent = r.source;
    const time = node.querySelector("time");
    time.textContent = formatDate(r.published_at);
    if (r.published_at) time.dateTime = r.published_at;
    node.querySelector(".snippet").textContent = r.snippet;
    node.querySelector(".bar").style.width = `${Math.max(4, (r.score / top) * 100)}%`;
    const label = SCORE_LABELS[data.method] + (data.recency ? ", after recency boost" : "");
    node.querySelector(".score-text").textContent = `${label}: ${r.score}`;
    list.append(node);
  }
  list.hidden = false;
  void list.offsetWidth; // restart the bar animation for each new ranking
  list.classList.add("fresh");
  const boost = data.recency ? ", with recent articles boosted" : "";
  setStatus(`${results.length} results for “${data.query}” using ${METHOD_NAMES[data.method]}${boost}, in ${Math.round(data.took_ms)} ms.`);
}

async function search({ push = true } = {}) {
  const q = input.value.trim();
  if (!q) return;
  const params = new URLSearchParams({ q, method: selectedMethod(), k: "10" });
  if (recency.checked) params.set("recency", "true");
  if (push) history.pushState(null, "", `?${params}`);

  controller?.abort();
  controller = new AbortController();
  empty.hidden = true;
  setStatus("Searching…");
  try {
    const response = await fetch(`/api/search?${params}`, { signal: controller.signal });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
    render(data);
  } catch (error) {
    if (error.name === "AbortError") return;
    list.hidden = true;
    setStatus(`Search failed: ${error.message}. Check that the backend is running (uvicorn sportsfinder.api.app:app).`, true);
  }
}

function loadFromUrl() {
  const params = new URLSearchParams(location.search);
  input.value = params.get("q") ?? "";
  const method = params.get("method");
  if (method && METHOD_NAMES[method]) document.getElementById(`m-${method}`).checked = true;
  recency.checked = params.get("recency") === "true";
  if (input.value) {
    search({ push: false });
  } else {
    list.hidden = true;
    empty.hidden = false;
    setStatus("");
  }
}

function timeAgo(iso) {
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 48) return `${hours} h ago`;
  return `${Math.round(hours / 24)} days ago`;
}

async function loadIndexInfo() {
  const info = document.getElementById("index-info");
  try {
    const stats = await (await fetch("/api/index/stats")).json();
    const count = stats.tfidf?.documents;
    if (count) document.getElementById("article-count").textContent = count.toLocaleString();
    const built = Object.values(stats.indexes).map((m) => m.built_at).sort().at(-1);
    info.textContent = `Index updated ${built ? timeAgo(built) : "at an unknown time"}. ${count?.toLocaleString() ?? "?"} articles, split into ${stats.indexes.vector?.chunks?.toLocaleString() ?? "?"} passages for vector search.`;
  } catch {
    info.textContent = "Index details unavailable: the backend is not responding.";
  }
}

form.addEventListener("submit", (event) => { event.preventDefault(); search(); });
form.ownerDocument.querySelectorAll('input[name="method"]').forEach((radio) =>
  radio.addEventListener("change", () => input.value.trim() && search()));
recency.addEventListener("change", () => input.value.trim() && search());
empty.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-q]");
  if (!button) return;
  input.value = button.dataset.q;
  search();
});
window.addEventListener("popstate", loadFromUrl);

loadFromUrl();
loadIndexInfo();
