"use strict";

const byId = (id) => document.getElementById(id);
let workspace = "";
let documentToDelete = null;

const SAMPLE_QUESTIONS = [
  ["Direct question", "How long is the free trial?"],
  ["Different words", "Can I get my money back if I paid for a whole year and changed my mind after two weeks?"],
  ["Exact code", "What does error QH-507 mean?"],
  ["Two documents", "Is single sign-on available on Growth, and what does it cost?"],
  ["Procedure", "How do I connect a mailbox?"],
  ["Not in the documents", "Is Quillhaven Desk HIPAA compliant?"],
];

const WRITER_NOTES = {
  local: "Answers are quoted from the documents on this computer. Nothing is sent out. Each question is answered on its own.",
  gemini: "Gemini writes the answers: your question and up to 6 retrieved passages are sent to Google. On the free tier, Google may use them to improve its products, so do not use confidential documents.",
  claude: "Claude writes the answers: your question and up to 6 retrieved passages are sent to the Anthropic API.",
};

const METRICS = {
  correct_behaviour: ["Correct behaviour", "Right answer or right abstention"],
  retrieval_hit_rate_at_3: ["Retrieval hit rate", "Expected passage in the top 3"],
  fully_correct_answers: ["Fully correct answers", "All expected points present"],
  correct_abstention: ["Correct abstention", "On unanswerable questions"],
  citation_coverage: ["Citation coverage", "Statements with a citation"],
  statement_support: ["Statement support", "Automatic word and number check"],
};

/* All text goes through textContent, so document content can never run as code. */
function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== "") element.textContent = text;
  return element;
}

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The app is not responding. Check that it is still running in the terminal.");
  }
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "The request was not valid. Please check your input.");
  }
  return body;
}

const postJson = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});
const workspacePath = (rest) => `/api/workspaces/${encodeURIComponent(workspace)}/${rest}`;
const percent = (value) => (value === null || value === undefined ? "n/a" : `${(value * 100).toFixed(1)}%`);

/* ---------- navigation and workspaces ---------- */

function showView(name) {
  for (const view of ["ask", "documents", "evaluation"]) byId(`view-${view}`).hidden = view !== name;
  for (const button of document.querySelectorAll("nav button")) {
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  if (name === "documents") loadDocuments();
  if (name === "evaluation") loadEvaluation();
}

async function loadStatus(selected) {
  const status = await api("/api/status");
  const select = byId("workspace");
  select.replaceChildren(...status.workspaces.map((id) => new Option(id, id)));
  workspace = status.workspaces.includes(selected) ? selected : (status.workspaces.includes("demo") ? "demo" : status.workspaces[0]);
  select.value = workspace;
  byId("notice").textContent = status.notice;
  byId("notice").hidden = !status.notice;
  byId("max-size").textContent = status.max_upload_mb;
  byId("writer-note").textContent = WRITER_NOTES[status.answer_writer];
  startWorkspace();
}

function startWorkspace() {
  const isDemo = workspace === "demo";
  byId("demo-label").hidden = !isDemo;
  byId("sample-questions").hidden = !isDemo;
  document.querySelectorAll(".exchange").forEach((exchange) => exchange.remove());
  byId("welcome").hidden = false;
  byId("upload-results").replaceChildren();
  if (!byId("view-documents").hidden) loadDocuments();
}

/* ---------- questions and answers ---------- */

async function ask(question) {
  const askedWorkspace = workspace;
  byId("welcome").hidden = true;
  const exchange = make("article", "exchange");
  const answerBox = make("div", "answer");
  answerBox.append(make("p", "hint", "Searching the documents…"));
  exchange.append(make("h3", "asked", question), answerBox);
  byId("conversation").append(exchange);
  exchange.scrollIntoView({ block: "start" });
  const button = byId("ask-form").querySelector("button");
  button.disabled = true;
  try {
    const answer = await postJson(workspacePath("questions"), { question });
    if (askedWorkspace === workspace) showAnswer(answerBox, answer);
  } catch (error) {
    answerBox.replaceChildren(make("p", "error", error.message));
  } finally {
    button.disabled = false;
  }
}

function showAnswer(box, answer) {
  box.replaceChildren();
  if (answer.notice) box.append(make("p", "answer-notice", answer.notice));
  if (!answer.answered) {
    box.append(make("p", "not-found", answer.not_found_message), make("p", "hint", answer.reason));
    addClosestSections(box, answer.evidence.retrieved || []);
    return;
  }
  const sources = make("div", "sources");
  const sourceBoxes = new Map();
  for (const citation of answer.citations) {
    const quotes = answer.statements.filter((s) => s.citation_numbers.includes(citation.number))
      .flatMap((s) => (s.quotes.length ? s.quotes : [s.text]));
    const source = makeSource(citation, quotes);
    sourceBoxes.set(citation.number, source);
    sources.append(source);
  }
  for (const statement of answer.statements) {
    const line = make("p", "statement", statement.text);
    for (const number of statement.citation_numbers) {
      const link = make("button", "cite", String(number));
      link.type = "button";
      link.setAttribute("aria-label", `Show source ${number}`);
      link.addEventListener("click", () => {
        sourceBoxes.forEach((source) => source.classList.remove("active"));
        const source = sourceBoxes.get(number);
        source.open = true;
        source.classList.add("active");
        source.scrollIntoView({ block: "nearest" });
      });
      line.append(link);
    }
    box.append(line);
  }
  if (answer.writer !== "local") box.append(make("p", "hint", `Written by ${answer.writer === "gemini" ? "Gemini" : "Claude"} from the sources below. Generated text can be wrong, so check the marked passages.`));
  if (answer.reason) box.append(make("p", "hint", answer.reason));
  box.append(sources);
}

/* After abstaining, point to places worth checking without presenting them as an answer. */
function addClosestSections(box, retrieved) {
  if (!retrieved.length) return;
  const list = make("ul", "closest");
  for (const result of retrieved.slice(0, 3)) {
    const item = make("li");
    item.append(make("strong", "", result.file_name), " ", make("span", "place", result.section.split(" > ").pop()));
    list.append(item);
  }
  const area = make("div", "sources");
  area.append(make("p", "hint", "Closest sections, which may not answer the question:"), list,
    make("p", "hint", "If you expected an answer, try the words the documents use."));
  box.append(area);
}

function describePlace(citation) {
  const parts = [];
  if (citation.page_start) {
    parts.push(citation.page_end !== citation.page_start
      ? `pages ${citation.page_start} to ${citation.page_end}` : `page ${citation.page_start}`);
  }
  if (citation.section) parts.push(citation.section.split(" > ").pop());
  return parts.join(", ");
}

function makeSource(citation, quotes) {
  const source = make("details", "source");
  source.open = true;
  const summary = make("summary");
  const title = make("span");
  title.append(make("strong", "", citation.file_name), " ", make("span", "place", describePlace(citation)));
  summary.append(make("span", "source-number", String(citation.number)), title, make("span", "toggle"));
  const passage = make("div", "passage");
  const lines = citation.passage.split("\n");
  if (lines.some((line) => line.includes(" | "))) addTable(passage, lines, quotes);
  else addText(passage, citation.passage, quotes);
  source.append(summary, passage);
  return source;
}

function addText(container, text, quotes) {
  const paragraph = make("p");
  let position = 0;
  const found = quotes.map((quote) => [text.indexOf(quote), quote.length]).filter(([start]) => start >= 0)
    .sort((a, b) => a[0] - b[0]);
  for (const [start, length] of found) {
    if (start < position) continue;
    paragraph.append(text.slice(position, start), make("mark", "", text.slice(start, start + length)));
    position = start + length;
  }
  paragraph.append(text.slice(position));
  container.append(paragraph);
}

function addTable(container, lines, quotes) {
  const firstRow = lines.findIndex((line) => line.includes(" | "));
  if (firstRow > 0) addText(container, lines.slice(0, firstRow).join(" "), quotes);
  const table = make("table");
  const header = lines[firstRow].split(" | ");
  const headRow = table.createTHead().insertRow();
  header.forEach((name) => headRow.append(make("th", "", name)));
  const body = table.createTBody();
  for (const line of lines.slice(firstRow + 1)) {
    const cells = line.split(" | ");
    const row = body.insertRow();
    cells.forEach((cell) => { row.insertCell().textContent = cell; });
    const asText = header.map((name, index) => `${name}: ${cells[index]}`).join("; ");
    if (quotes.includes(asText) || quotes.some((quote) => quote.split("\n").some((part) => part && line.includes(part)))) row.className = "marked";
  }
  container.append(table);
}

/* ---------- documents ---------- */

function formatSize(bytes) {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function showMessage(text, ok) {
  byId("upload-results").append(make("li", ok ? "ok" : "fail", text));
}

async function loadDocuments() {
  const requested = workspace;
  let documents;
  try {
    documents = await api(workspacePath("documents"));
  } catch (error) {
    showMessage(error.message, false);
    return;
  }
  if (requested !== workspace) return;
  byId("documents-table").hidden = documents.length === 0;
  byId("no-documents").hidden = documents.length > 0;
  byId("documents-table").tBodies[0].replaceChildren(...documents.map(makeDocumentRow));
}

function makeDocumentRow(item) {
  const row = make("tr");
  const name = make("td", "", item.file_name);
  if (item.is_sample) name.append(make("span", "tag", "sample"));
  if (item.needs_reindex) name.append(make("span", "tag", "needs reindex"));
  const actions = make("td");
  const reindex = make("button", "quiet", "Reindex");
  reindex.setAttribute("aria-label", `Reindex ${item.file_name}`);
  reindex.addEventListener("click", () => reindexDocument(item, reindex));
  const remove = make("button", "quiet", "Delete");
  remove.setAttribute("aria-label", `Delete ${item.file_name}`);
  remove.addEventListener("click", () => {
    documentToDelete = item;
    byId("delete-name").textContent = item.file_name;
    byId("delete-dialog").returnValue = "";
    byId("delete-dialog").showModal();
  });
  actions.append(reindex, " ", remove);
  row.append(name, make("td", "number", item.page_count ? String(item.page_count) : "–"),
    make("td", "number", String(item.chunk_count)), make("td", "number", formatSize(item.size_bytes)),
    make("td", "", new Date(item.indexed_at).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })), actions);
  return row;
}

async function reindexDocument(item, button) {
  byId("upload-results").replaceChildren();
  button.disabled = true;
  button.textContent = "Reindexing…";
  try {
    const updated = await api(workspacePath(`documents/${item.document_id}/reindex`), { method: "POST" });
    showMessage(`${updated.file_name}: reindexed, ${updated.chunk_count} passage(s).`, true);
  } catch (error) {
    showMessage(`${item.file_name}: ${error.message}`, false);
  }
  loadDocuments();
}

async function uploadFiles(files) {
  if (!files.length) return;
  byId("upload-results").replaceChildren(make("li", "hint", `Indexing ${files.length} file(s)…`));
  const form = new FormData();
  for (const file of files) form.append("files", file);
  try {
    const results = await api(workspacePath("documents"), { method: "POST", body: form });
    byId("upload-results").replaceChildren();
    results.forEach((result) => showMessage(`${result.file_name}: ${result.message}`, result.ok));
  } catch (error) {
    byId("upload-results").replaceChildren();
    showMessage(error.message, false);
  }
  loadDocuments();
}

/* ---------- evaluation ---------- */

async function loadEvaluation() {
  try {
    showEvaluation(await api("/api/evaluation"));
  } catch (error) {
    byId("evaluation-info").textContent = error.message;
  }
}

async function runEvaluation() {
  const button = byId("run-evaluation");
  button.disabled = true;
  button.textContent = "Running…";
  byId("evaluation-info").textContent = "Asking every question in the evaluation set. This can take one to two minutes.";
  try {
    showEvaluation(await api("/api/evaluation", { method: "POST" }));
  } catch (error) {
    byId("evaluation-info").textContent = error.message;
  }
  button.disabled = false;
  button.textContent = "Run evaluation";
}

function showEvaluation(result) {
  const date = new Date(result.created_at).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
  byId("evaluation-info").textContent = `${result.overall.question_count} questions on ${result.document_count} fictional sample documents. `
    + `Search model: ${result.embedder}. Reranker: ${result.reranker}. Answer writer: ${result.answer_writer}. Last run: ${date}.`;
  byId("evaluation-content").replaceChildren(
    makeTiles(result), makeSearchCharts(result), makeCategoryTable(result), makeQuestionTable(result), makeLimitations(result));
}

function makePanel(title, note) {
  const panel = make("section", "panel");
  panel.append(make("h3", "", title));
  if (note) panel.append(make("p", "hint", note));
  return panel;
}

function makeTiles(result) {
  /* The held-out questions were never used for tuning, so they are the headline. */
  const headline = result.by_split.holdout || result.overall;
  const panel = make("section");
  panel.append(make("h3", "", `Results on ${headline.question_count} held-out questions`),
    make("p", "hint", "These questions were written separately and were not used to tune the system."));
  const tiles = make("div", "tiles");
  for (const [key, [label, explanation]] of Object.entries(METRICS)) {
    const tile = make("div", "tile");
    tile.append(make("div", "label", label), make("div", "value", percent(headline[key])), make("div", "detail", explanation));
    if (result.by_split.dev) tile.append(make("div", "detail", `Development questions: ${percent(result.by_split.dev[key])}`));
    tiles.append(tile);
  }
  panel.append(tiles);
  return panel;
}

function makeSearchCharts(result) {
  const panel = makePanel("Search method comparison", "Share of answerable questions where the expected passage was found.");
  const charts = make("div", "charts");
  for (const [key, title] of [["hit_rate_at_1", "Expected passage ranked first"], ["hit_rate_at_3", "Expected passage in the top 3"]]) {
    const chart = make("div", "chart");
    chart.append(make("h4", "", title));
    for (const [method, rates] of Object.entries(result.search_comparison)) {
      const row = make("div", "bar-row");
      row.title = `${method}: ${percent(rates[key])}. ${title}.`;
      row.append(make("span", "", method), makeBar(rates[key]), make("span", "number", percent(rates[key])));
      chart.append(row);
    }
    charts.append(chart);
  }
  panel.append(charts);
  return panel;
}

function makeBar(value) {
  const namespace = "http://www.w3.org/2000/svg";
  const bar = document.createElementNS(namespace, "svg");
  bar.setAttribute("class", "bar");
  bar.setAttribute("aria-hidden", "true");
  /* The bar starts left of the visible area, so only its data end is rounded. */
  const fill = document.createElementNS(namespace, "rect");
  for (const [name, setting] of [["x", "-4"], ["height", "14"], ["rx", "4"]]) fill.setAttribute(name, setting);
  fill.style.width = `calc(${value * 100}% + 4px)`;
  bar.append(fill);
  return bar;
}

function makeTable(columns, numberColumns) {
  const table = make("table");
  const head = table.createTHead().insertRow();
  columns.forEach((name, index) => head.append(make("th", numberColumns.includes(index) ? "number" : "", name)));
  table.createTBody();
  const scroll = make("div", "table-scroll");
  scroll.append(table);
  return [scroll, table.tBodies[0]];
}

function makeCategoryTable(result) {
  const panel = makePanel("Results by question type");
  const [scroll, body] = makeTable(["Type", "Questions", "Correct behaviour", "Hit rate, top 3"], [1, 2, 3]);
  for (const [category, summary] of Object.entries(result.by_category)) {
    const row = body.insertRow();
    row.append(make("td", "", category.replace("_", " ")), make("td", "number", String(summary.question_count)),
      make("td", "number", percent(summary.correct_behaviour)), make("td", "number", percent(summary.retrieval_hit_rate_at_3)));
  }
  panel.append(scroll);
  return panel;
}

function makeQuestionTable(result) {
  const panel = makePanel("Every question");
  const [scroll, body] = makeTable(["Question", "Result", "What the assistant did"], []);
  const filter = make("label");
  const checkbox = make("input");
  checkbox.type = "checkbox";
  checkbox.checked = true;
  filter.append(checkbox, "Only wrong results");
  const filters = make("div", "filters");
  filters.append(filter);
  const fill = () => {
    const rows = result.questions.filter((question) => !checkbox.checked || !question.correct);
    body.replaceChildren(...rows.map((question) => {
      const row = make("tr");
      const name = make("td", "", question.question);
      name.append(make("div", "hint", `${question.id}, ${question.split}, ${question.category.replace("_", " ")}`));
      row.append(name, make("td", `outcome ${question.correct ? "ok" : "fail"}`, question.correct ? "✓ Correct" : "✗ Wrong"),
        make("td", "answer-cell", question.answered ? question.answer : `Abstained. ${question.reason}`));
      return row;
    }));
  };
  checkbox.addEventListener("change", fill);
  fill();
  panel.append(filters, scroll);
  return panel;
}

function makeLimitations(result) {
  const panel = makePanel("Limitations of this evaluation");
  const list = make("ul", "limitations");
  result.limitations.forEach((text) => list.append(make("li", "", text)));
  panel.append(list);
  return panel;
}

/* ---------- events ---------- */

document.querySelectorAll("nav button").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
byId("workspace").addEventListener("change", (event) => { workspace = event.target.value; startWorkspace(); });

byId("sample-questions").append(...SAMPLE_QUESTIONS.map(([kind, question]) => {
  const button = make("button", "sample");
  button.type = "button";
  button.append(make("span", "", kind), make("span", "", question));
  button.addEventListener("click", () => ask(question));
  return button;
}));

byId("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = byId("question").value.trim();
  if (!question || event.submitter?.disabled) return;
  byId("question").value = "";
  ask(question);
});

byId("files").addEventListener("change", (event) => { uploadFiles([...event.target.files]); event.target.value = ""; });
const dropArea = byId("drop-area");
for (const name of ["dragenter", "dragover"]) {
  dropArea.addEventListener(name, (event) => { event.preventDefault(); dropArea.classList.add("over"); });
}
for (const name of ["dragleave", "drop"]) dropArea.addEventListener(name, () => dropArea.classList.remove("over"));
dropArea.addEventListener("drop", (event) => { event.preventDefault(); uploadFiles([...event.dataTransfer.files]); });

byId("load-samples").addEventListener("click", async () => {
  byId("upload-results").replaceChildren(make("li", "hint", "Loading the fictional sample documents…"));
  try {
    const { added } = await api(workspacePath("samples"), { method: "POST" });
    byId("upload-results").replaceChildren();
    showMessage(added ? `Added ${added} fictional sample document(s).` : "All sample documents are already here.", true);
  } catch (error) {
    byId("upload-results").replaceChildren();
    showMessage(error.message, false);
  }
  loadDocuments();
});

byId("delete-dialog").addEventListener("close", async () => {
  const item = documentToDelete;
  documentToDelete = null;
  if (byId("delete-dialog").returnValue !== "delete" || !item) return;
  byId("upload-results").replaceChildren();
  try {
    await api(workspacePath(`documents/${item.document_id}`), { method: "DELETE" });
    showMessage(`${item.file_name}: deleted.`, true);
  } catch (error) {
    showMessage(`${item.file_name}: ${error.message}`, false);
  }
  loadDocuments();
});

byId("new-workspace").addEventListener("click", () => {
  byId("workspace-name").value = "";
  byId("workspace-error").textContent = "";
  byId("workspace-dialog").showModal();
});
byId("workspace-dialog").querySelector("form").addEventListener("submit", async (event) => {
  if (event.submitter?.value !== "create") return;
  event.preventDefault();
  const name = byId("workspace-name").value.trim();
  if (!name) { byId("workspace-error").textContent = "Enter a name for the workspace."; return; }
  try {
    await postJson("/api/workspaces", { workspace_id: name });
    byId("workspace-dialog").close();
    await loadStatus(name);
    showView("documents");
  } catch (error) {
    byId("workspace-error").textContent = error.message;
  }
});
byId("run-evaluation").addEventListener("click", runEvaluation);

loadStatus("demo").catch((error) => {
  byId("notice").textContent = error.message;
  byId("notice").hidden = false;
});
