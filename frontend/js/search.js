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
const freshNote = document.getElementById("fresh-note");
const FRESH_NOTE = freshNote.textContent;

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
  freshNote.textContent = data.answer
    ? "New articles that match your question. They are not used in this answer yet. Ask again in a few minutes to include them in the search."
    : FRESH_NOTE;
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
const PAGE_SIZE = 10;
const MAX_RESULTS = 50; // fetched once, then paged in the browser so ranks never shift between pages
const pager = document.getElementById("pager");
let controller = null;
let current = null; // the last plain search: { key, data }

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
    answerNote.textContent = `Written by ${data.model} from the ${data.sources.length} articles below, in ${seconds} s. Check the cited articles before relying on it.`;
    answerStale.textContent = data.stale_note ?? "";
    answerStale.hidden = !data.stale_note;
  } else {
    answerBox.classList.add("failed");
    answerStale.hidden = true;
    answerText.textContent = "No answer could be written.";
    answerNote.textContent = `The language model is unavailable: ${data.error}. The search results below are unaffected. To use a local model, install Ollama and run “ollama pull qwen3:8b”.`;
  }
}

function searchKey() {
  return JSON.stringify([input.value.trim(), selectedMethod(), recency.checked]);
}

function renderPager(page, pages) {
  pager.hidden = pages < 2;
  const button = (label, target, name) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.dataset.page = target;
    if (name) b.setAttribute("aria-label", name);
    b.disabled = target < 1 || target > pages;
    if (target === page) b.setAttribute("aria-current", "page");
    return b;
  };
  pager.replaceChildren(
    button("Previous", page - 1, "Previous page"),
    ...Array.from({ length: pages }, (_, i) => button(i + 1, i + 1, `Page ${i + 1}`)),
    button("Next", page + 1, "Next page"),
  );
}

// Show one page of the last search; out-of-range pages (hand-edited URLs) are clamped.
function showPage(page) {
  const { data } = current;
  const pages = Math.max(1, Math.ceil(data.results.length / PAGE_SIZE));
  page = Math.min(Math.max(1, page || 1), pages);
  render(data, [], page);
  renderPager(page, pages);
  if (!list.hidden) statusEl.textContent += freshnessNote(data);
}

// page: show only that page of results; null shows them all (used by Ask).
function render(data, cited = [], page = null) {
  list.replaceChildren();
  list.classList.remove("fresh");
  const results = data.results;
  if (results.length === 0) {
    list.hidden = true;
    setStatus(`No articles match “${data.query}” with ${METHOD_NAMES[data.method]}. Try other words or switch to Vector, which matches by meaning.`);
    return;
  }
  const top = Math.max(...results.map((r) => r.score)) || 1;
  const first = page ? (page - 1) * PAGE_SIZE : 0;
  const shown = page ? results.slice(first, first + PAGE_SIZE) : results;
  for (const r of shown) {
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
  const total = results.length === MAX_RESULTS ? `the top ${MAX_RESULTS}` : results.length;
  const range = shown.length < results.length
    ? `Results ${first + 1}–${first + shown.length} of ${total}`
    : `${results.length} ${results.length === 1 ? "result" : "results"}`;
  setStatus(`${range} for “${data.query}” using ${METHOD_NAMES[data.method]}${boost}, in ${Math.round(data.took_ms)} ms.`);
}

// Read /api/ask/stream: one JSON object per line. Shows the articles first, then the answer as it is written.
async function streamAnswer(body, signal) {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(typeof problem.detail === "string" ? problem.detail : `Server returned ${response.status}`);
  }
  const data = {};
  let text = "";
  const handle = (event) => {
    const { type, ...fields } = event;
    if (type === "token") {
      if (!text) answerText.classList.remove("pending");
      text += event.text;
      renderAnswer(text);
      return;
    }
    Object.assign(data, fields);
    if (type === "results") {
      render({ ...data, took_ms: data.search_ms });
    } else if (type === "done") {
      showAnswer(data);
      render({ ...data, took_ms: data.search_ms }, data.cited);
      answerBox.setAttribute("aria-busy", "false");
    } else if (type === "fresh") {
      renderFresh(data);
      if (!list.hidden) statusEl.textContent += freshnessNote(data);
    }
  };
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line.trim()) handle(JSON.parse(line));
  }
  if (data.answer === undefined) throw new Error("the answer was cut off");
}

async function search({ push = true, ask = false, page = 1 } = {}) {
  const q = input.value.trim();
  if (!q) return;
  const params = new URLSearchParams({ q, method: selectedMethod() });
  if (recency.checked) params.set("recency", "true");
  if (ask) params.set("ask", "1");
  if (push) history.pushState(null, "", `?${params}`);

  controller?.abort();
  controller = new AbortController();
  empty.hidden = true;
  current = null;
  pager.hidden = true;
  const key = searchKey();
  try {
    let data;
    if (ask) {
      answerBox.hidden = false;
      answerBox.classList.remove("failed");
      answerText.classList.add("pending");
      answerText.textContent = "Reading up to 8 top articles. The answer will appear here as it is written.";
      answerNote.textContent = "";
      answerStale.hidden = true;
      list.hidden = true;
      setStatus("");
      freshBox.hidden = true;
      answerBox.setAttribute("aria-busy", "true"); // screen readers wait for the finished answer
      await streamAnswer({ q, method: selectedMethod(), recency: recency.checked }, controller.signal);
      return;
    } else {
      answerBox.hidden = true;
      setStatus("Searching…");
      const response = await fetch(`/api/search?${params}&k=${MAX_RESULTS}`, { signal: controller.signal });
      data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
    }
    current = { key, data };
    showPage(page);
    renderFresh(data);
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
  const ask = params.get("ask") === "1";
  const page = parseInt(params.get("page"), 10) || 1;
  if (input.value && !ask && current?.key === searchKey()) {
    showPage(page); // Back/Forward between pages of the same search needs no new request
  } else if (input.value) {
    search({ push: false, ask, page });
  } else {
    controller?.abort();
    current = null;
    pager.hidden = true;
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
pager.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-page]");
  if (!button || !current) return;
  const params = new URLSearchParams(location.search);
  params.set("page", button.dataset.page);
  history.pushState(null, "", `?${params}`);
  showPage(Number(button.dataset.page));
  statusEl.scrollIntoView({ block: "start" });
  pager.querySelector('[aria-current="page"]')?.focus({ preventScroll: true });
});
window.addEventListener("popstate", loadFromUrl);

loadFromUrl();
loadIndexInfo();
