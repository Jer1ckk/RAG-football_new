// Index explorer: /api/index/term/{word} and /api/index/stats.

const form = document.getElementById("term-form");
const wordInput = document.getElementById("word");
const statusEl = document.getElementById("term-status");
const result = document.getElementById("term-result");
let totalDocs = null;

const fmt = (n) => n.toLocaleString();

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

async function lookUp(word, push = true) {
  statusEl.classList.remove("error");
  statusEl.textContent = "Looking up…";
  if (push) history.replaceState(null, "", `?word=${encodeURIComponent(word)}`);
  try {
    const response = await fetch(`/api/index/term/${encodeURIComponent(word)}?limit=15`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
    if (data.df === 0) {
      result.hidden = true;
      statusEl.textContent = `“${data.word}” becomes the term “${data.term}”, which appears in no article.`;
      return;
    }
    document.getElementById("t-term").textContent = data.term;
    document.getElementById("t-df").textContent = fmt(data.df);
    document.getElementById("t-idf").textContent = data.idf.toFixed(3);
    document.getElementById("t-n").textContent = totalDocs ? fmt(totalDocs) : "all";
    const body = document.getElementById("postings");
    body.replaceChildren();
    for (const p of data.postings) {
      const row = document.createElement("tr");
      row.append(cell(p.article_id), cell(p.title ?? "(not in database)", "wrap"), cell(fmt(p.doc_length)), cell(p.weight.toFixed(4)));
      body.append(row);
    }
    result.hidden = false;
    const share = totalDocs ? ` (${((data.df / totalDocs) * 100).toFixed(1)}% of articles)` : "";
    statusEl.textContent = `“${data.word}” is stored as “${data.term}” and appears in ${fmt(data.df)} articles${share}. Showing the top ${data.postings.length}.`;
  } catch (error) {
    result.hidden = true;
    statusEl.classList.add("error");
    statusEl.textContent = error.message;
  }
}

async function loadStats() {
  try {
    const stats = await (await fetch("/api/index/stats")).json();
    const t = stats.tfidf;
    totalDocs = t.documents;
    const facts = [
      ["Articles", fmt(t.documents)],
      ["Vocabulary (terms)", fmt(t.vocabulary_size)],
      ["Postings", fmt(t.postings)],
      ["Average article length", `${t.avg_doc_length.toFixed(0)} terms`],
      ["Terms in only one article", fmt(t.terms_in_one_document)],
    ];
    if (stats.indexes.vector) facts.push(["Vector passages", fmt(stats.indexes.vector.chunks)]);
    document.getElementById("stats-facts").replaceChildren(...facts.map(([label, value]) => {
      const div = document.createElement("div");
      div.innerHTML = "<dt></dt><dd></dd>";
      div.querySelector("dt").textContent = label;
      div.querySelector("dd").textContent = value;
      return div;
    }));
    document.getElementById("common").replaceChildren(...t.most_common_terms.map(([term, df]) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.innerHTML = `${term} <small>${fmt(df)}</small>`;
      button.addEventListener("click", () => { wordInput.value = term; lookUp(term); });
      li.append(button);
      return li;
    }));
  } catch {
    document.getElementById("stats-facts").textContent = "Index statistics unavailable: the backend is not responding.";
  }
}

form.addEventListener("submit", (event) => { event.preventDefault(); lookUp(wordInput.value.trim()); });

await loadStats();
const initial = new URLSearchParams(location.search).get("word");
if (initial) { wordInput.value = initial; lookUp(initial, false); }
