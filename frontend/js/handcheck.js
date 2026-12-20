// Blind hand-check: grade each (query, article) pair; grades are saved to evaluation/data/handcheck.csv.

const $ = (id) => document.getElementById(id);
let rows = [];
let current = 0;

const graded = () => rows.filter((r) => r.grade !== null).length;
const firstOpen = (from = 0) => {
  for (let step = 0; step < rows.length; step++) {
    const i = (from + step) % rows.length;
    if (rows[i].grade === null) return i;
  }
  return -1;
};

function updateProgress() {
  const n = graded();
  $("progress-bar").style.width = `${(n / rows.length) * 100}%`;
  $("progress-text").textContent = `${n} of ${rows.length} graded.`;
  $("progress-text").classList.remove("error");
}

function show(index) {
  current = index;
  const r = rows[index];
  $("card").hidden = false;
  $("done").hidden = true;
  $("hc-position").textContent = `${index + 1} of ${rows.length}`;
  $("hc-query").textContent = r.query;
  $("hc-need").textContent = r.information_need;
  $("hc-title").textContent = r.title;
  $("hc-text").textContent = r.opening_text;
  document.querySelectorAll(".hc-grades button").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.grade) === r.grade)));
  $("prev").disabled = index === 0;
  $("next").disabled = index === rows.length - 1;
}

async function save(grade) {
  const index = current;
  const response = await fetch(`/api/handcheck/${index}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ grade }),
  });
  if (!response.ok) {
    $("progress-text").textContent = `Could not save that grade (server returned ${response.status}). Check that the app is still running, then try again.`;
    $("progress-text").classList.add("error");
    return;
  }
  rows[index].grade = grade;
  updateProgress();
  const next = firstOpen(index + 1);
  if (next === -1) await finish();
  else show(next);
}

async function finish() {
  $("card").hidden = true;
  $("done").hidden = false;
  const response = await fetch("/api/handcheck/agreement");
  const data = await response.json();
  if (!response.ok) {
    $("agreement-summary").textContent = data.detail;
    return;
  }
  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  $("agreement-summary").textContent =
    `You and Claude gave the same grade on ${pct(data.exact)} of ${data.graded} articles ` +
    `(Cohen's kappa ${data.kappa.toFixed(3)}, ${data.kappa_label} agreement). ` +
    `On relevant versus not relevant, you agree on ${pct(data.binary)} ` +
    `(kappa ${data.binary_kappa.toFixed(3)}, ${data.binary_kappa_label}). ` +
    (data.disagreements.length ? `The ${data.disagreements.length} disagreements are listed below.` : "There were no disagreements.");
  const table = $("disagreements");
  table.replaceChildren();
  if (!data.disagreements.length) return;
  table.innerHTML = "<thead><tr><th>Query</th><th>Article</th><th class=\"wrap\">Title</th><th>You</th><th>Claude</th></tr></thead><tbody></tbody>";
  for (const d of data.disagreements) {
    const tr = document.createElement("tr");
    for (const [value, cls] of [[d.query_id], [d.article_id], [d.title, "wrap"], [d.you], [d.claude]]) {
      const td = document.createElement("td");
      td.textContent = value;
      if (cls) td.className = cls;
      tr.append(td);
    }
    table.tBodies[0].append(tr);
  }
}

document.querySelectorAll(".hc-grades button").forEach((b) =>
  b.addEventListener("click", () => save(Number(b.dataset.grade))));
$("prev").addEventListener("click", () => current > 0 && show(current - 1));
$("next").addEventListener("click", () => current < rows.length - 1 && show(current + 1));
$("next-open").addEventListener("click", () => {
  const next = firstOpen(current + 1);
  if (next === -1) finish(); else show(next);
});
$("review").addEventListener("click", () => show(0));
document.addEventListener("keydown", (event) => {
  if ($("card").hidden || event.metaKey || event.ctrlKey || event.altKey) return;
  if (["0", "1", "2"].includes(event.key)) save(Number(event.key));
  else if (event.key === "ArrowLeft" && current > 0) show(current - 1);
  else if (event.key === "ArrowRight" && current < rows.length - 1) show(current + 1);
});

try {
  const response = await fetch("/api/handcheck");
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail ?? `Server returned ${response.status}`);
  rows = data.rows;
  updateProgress();
  const open = firstOpen();
  if (open === -1) await finish(); else show(open);
} catch (error) {
  $("progress-text").textContent = `Could not load the hand-check: ${error.message}.`;
  $("progress-text").classList.add("error");
}
