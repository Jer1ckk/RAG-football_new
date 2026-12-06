// Search page: talks to /api/search and /api/index/stats.

const form = document.getElementById("search-form");
const input = document.getElementById("q");
const recency = document.getElementById("recency");
const statusEl = document.getElementById("status");
const list = document.getElementById("results");
const empty = document.getElementById("empty");
const template = document.getElementById("result-template");
const answerBox = document.getElementById("answer");
const answerText = document.getElementById("answer-text");
const answerNote = document.getElementById("answer-note");
const answerStale = document.getElementById("answer-stale");
const freshBox = document.getElementById("fresh");
const freshList = document.getElementById("fresh-list");

function renderFresh(data) {
  const fresh = data.fresh ?? [];
  freshList.replaceChildren(...fresh.map((f) => {
    const li = document.createElement("li");
    const link = document.createElement("a");
    link.href = f.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = f.title;
    const meta = document.createElement("span");
    meta.textContent = `${f.source}, ${f.published_at ? timeAgo(f.published_at + "Z") : "just now"}`;
    li.append(link, meta);
    return li;
  }));
  freshBox.hidden = fresh.length === 0;
}

function freshnessNote(data) {
  const f = data.freshness;
  if (!f) return "";
  if (f.checked_now) {
    const found = f.new_articles === 1 ? "1 new article" : `${f.new_articles} new articles`;
    return ` These results were older than 6 hours, so the sites were checked just now: ${found} found.`;
  }
  return f.last_checked ? ` Sites last checked for new articles ${timeAgo(f.last_checked)}.` : "";
}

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

// Turn "[1]" markers into links to the matching result.
function renderAnswer(text) {
  answerText.replaceChildren();
  for (const part of text.split(/(\[\d+\])/)) {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const link = document.createElement("a");
      link.className = "cite";
      link.href = `#r-${match[1]}`;
      link.textContent = match[1];
      link.setAttribute("aria-label", `Source ${match[1]}`);
      answerText.append(link);
    } else {
      answerText.append(part);
    }
  }
}

function showAnswer(data) {
  answerBox.hidden = false;
  answerText.classList.remove("pending");
  if (data.answer) {
    answerBox.classList.remove("failed");
    renderAnswer(data.answer);
    const seconds = (data.took_ms / 1000).toFixed(1);
    answerNote.textContent = `Written by ${data.model} from the top ${data.sources.length} results, in ${seconds} s. Check the cited articles before relying on it.`;
    answerStale.textContent = data.stale_note ?? "";
    answerStale.hidden = !data.stale_note;
  } else {
    answerBox.classList.add("failed");
    answerStale.hidden = true;
    answerText.textContent = "No answer could be written.";
    answerNote.textContent = `The language model is unavailable: ${data.error}. The search results below are unaffected. To use a local model, install Ollama and run “ollama pull qwen3:8b”.`;
  }
}

function render(data, cited = []) {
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
    node.querySelector(".result").id = `r-${r.rank}`;
    if (cited.includes(r.rank)) node.querySelector(".cited-badge").hidden = false;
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

async function search({ push = true, ask = false } = {}) {
  const q = input.value.trim();
  if (!q) return;
  const params = new URLSearchParams({ q, method: selectedMethod(), k: "10" });
  if (recency.checked) params.set("recency", "true");
  if (ask) params.set("ask", "1");
  if (push) history.pushState(null, "", `?${params}`);

  controller?.abort();
  controller = new AbortController();
  empty.hidden = true;
  try {
    let data;
    if (ask) {
      answerBox.hidden = false;
      answerBox.classList.remove("failed");
      answerText.classList.add("pending");
      answerText.textContent = "Reading the top 5 articles and writing an answer. A local model can take 10 to 30 seconds.";
      answerNote.textContent = "";
      answerStale.hidden = true;
      list.hidden = true;
      setStatus("");
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ q, method: selectedMethod(), recency: recency.checked }),
        signal: controller.signal,
      });
      data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
      showAnswer(data);
      data.took_ms = data.search_ms;
    } else {
      answerBox.hidden = true;
      setStatus("Searching…");
      const response = await fetch(`/api/search?${params}`, { signal: controller.signal });
      data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
    }
    render(data, data.cited ?? []);
    renderFresh(data);
    if (!list.hidden) statusEl.textContent += freshnessNote(data);
  } catch (error) {
    if (error.name === "AbortError") return;
    list.hidden = true;
    answerBox.hidden = true;
    freshBox.hidden = true;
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
    search({ push: false, ask: params.get("ask") === "1" });
  } else {
    list.hidden = true;
    answerBox.hidden = true;
    freshBox.hidden = true;
    empty.hidden = false;
    setStatus("");
  }
}

function timeAgo(iso) {
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (minutes < 1) return "just now";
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
    const refresh = stats.refresh;
    if (refresh?.running) info.textContent += " Fetching new articles now.";
    else if (refresh?.last_finished) info.textContent += ` New articles last fetched ${timeAgo(refresh.last_finished)}; this runs every ${refresh.interval_minutes} min.`;
    else if (refresh) info.textContent += ` New articles are fetched every ${refresh.interval_minutes} min.`;
  } catch {
    info.textContent = "Index details unavailable: the backend is not responding.";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  search({ ask: event.submitter?.value === "ask" });
});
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
