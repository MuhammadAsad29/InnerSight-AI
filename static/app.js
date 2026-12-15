const state = {
  suites: [],
  suite: null,
  providers: [],
  activeRun: null,
  runFilter: "all",
  caseFilter: "all",
};

const byId = (id) => document.getElementById(id);
const make = (tag, className = "", text = "") => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
};

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = body && typeof body === "object" ? body.detail : body;
    const message = Array.isArray(detail)
      ? detail.map((item) => item.msg || "Invalid input").join(" ")
      : (detail || `Request failed (${response.status}).`);
    throw new Error(message);
  }
  return body;
}

function showError(id, message) {
  byId(id).textContent = message || "";
}

function statusChip(status, label = status.replaceAll("_", " ")) {
  return make("span", `status-chip ${status}`, label);
}

function addEmpty(parent, message) {
  parent.replaceChildren(make("div", "empty-note", message));
}

function fillLabelSelect(select, labels, selected = "", includeUnknown = true) {
  const options = [];
  if (includeUnknown) {
    const unknown = make("option", "", "Needs review / unknown");
    unknown.value = "";
    options.push(unknown);
  }
  for (const label of labels) {
    const option = make("option", "", label);
    option.value = label;
    options.push(option);
  }
  select.replaceChildren(...options);
  select.value = selected || "";
}

async function loadConfig() {
  const config = await request("/api/config");
  state.providers = config.providers;
  renderModels();
}

async function loadSuites(selectId = null) {
  state.suites = await request("/api/suites");
  renderSuites();
  if (selectId) {
    await selectSuite(selectId);
  } else if (state.suite && state.suites.some((item) => item.id === state.suite.id)) {
    await selectSuite(state.suite.id);
  } else if (state.suites.length) {
    await selectSuite(state.suites[0].id);
  } else {
    state.suite = null;
    showWorkspace();
  }
}

function renderSuites() {
  const list = byId("suite-list");
  list.replaceChildren();
  for (const suite of state.suites) {
    const button = make("button", `suite-nav-button ${state.suite?.id === suite.id ? "active" : ""}`);
    button.type = "button";
    button.setAttribute("aria-current", state.suite?.id === suite.id ? "page" : "false");
    button.addEventListener("click", () => selectSuite(suite.id));
    button.append(make("strong", "", suite.name), make("span", "", `${suite.case_count} test cases`));
    list.append(button);
  }
}

async function selectSuite(id) {
  state.suite = await request(`/api/suites/${encodeURIComponent(id)}`);
  state.activeRun = null;
  state.runFilter = "all";
  renderSuites();
  showWorkspace();
  renderSuite();
}

function showWorkspace() {
  byId("empty-state").hidden = Boolean(state.suite);
  byId("suite-workspace").hidden = !state.suite;
  byId("page-title").textContent = state.suite ? "Model evaluation" : "Evaluate with confidence";
}

function renderSuite() {
  const suite = state.suite;
  if (!suite) return;
  byId("suite-name").textContent = suite.name;
  byId("suite-description").textContent = suite.task_description;
  byId("case-count").textContent = `${suite.cases.length} ${suite.cases.length === 1 ? "case" : "cases"}`;
  byId("export-cases-json").href = `/api/suites/${encodeURIComponent(suite.id)}/export?format=json`;
  byId("export-cases-csv").href = `/api/suites/${encodeURIComponent(suite.id)}/export?format=csv`;
  byId("suite-form-name").value = suite.name;
  byId("suite-form-task").value = suite.task_description;
  byId("suite-form-labels").value = suite.labels.join("\n");
  byId("suite-form-rules").value = Object.keys(suite.validation_rules).length
    ? JSON.stringify(suite.validation_rules, null, 2)
    : "";
  fillLabelSelect(byId("case-label"), suite.labels);
  renderCases();
  renderModels();
  renderRunHistory();
  renderActiveRun();
}

function renderModels() {
  const container = byId("model-options");
  if (!container) return;
  container.replaceChildren();
  for (const provider of state.providers) {
    for (const modelId of provider.models) {
      const label = make("label", "model-option");
      const checkbox = make("input");
      checkbox.type = "checkbox";
      checkbox.name = "models";
      checkbox.value = modelId;
      const text = make("span");
      text.append(make("strong", "", provider.provider), make("small", "", modelId));
      label.append(checkbox, text, statusChip(provider.configured ? "approved" : "needs_review", provider.configured ? "key ready" : "key missing"));
      container.append(label);
    }
  }
}

function caseFilterMatch(item) {
  if (state.caseFilter === "all") return true;
  if (state.caseFilter === "invalid") return item.validation_status === "invalid";
  return item.review_status === state.caseFilter;
}

function renderCases() {
  if (!state.suite) return;
  const container = byId("cases-list");
  const cases = state.suite.cases.filter(caseFilterMatch);
  if (!cases.length) {
    addEmpty(container, state.suite.cases.length ? "No cases match this filter." : "No test cases yet. Add one manually or generate deterministic edge cases above.");
    return;
  }
  container.replaceChildren();
  for (const item of cases) {
    const card = make("article", "case-card");
    const top = make("div", "case-top");
    const details = make("div");
    details.append(make("h4", "", item.input));
    const meta = make("div", "case-meta");
    meta.append(
      make("span", "", `Expected: ${item.expected_label || "Unassigned"}`),
      make("span", "", "·"),
      make("span", "", item.source_type),
      make("span", "", "·"),
      statusChip(item.validation_status, `validation: ${item.validation_status.replaceAll("_", " ")}`),
      statusChip(item.review_status),
    );
    if (item.duplicate_of) meta.append(statusChip("invalid", "duplicate detected"));
    details.append(meta);
    if (item.generation_method) {
      const method = make("p", "helper-text", `Generated by ${item.generation_method}`);
      details.append(method);
    }
    if (item.notes) details.append(make("p", "helper-text", item.notes));
    if (item.validation_message) details.append(make("p", "form-error", item.validation_message));
    top.append(details);
    const actions = make("div", "case-actions");
    const edit = make("button", "button secondary", "Edit");
    edit.type = "button";
    edit.setAttribute("aria-label", `Edit case: ${item.input}`);
    edit.dataset.action = "edit";
    edit.dataset.id = item.id;
    actions.append(edit);
    if (item.review_status !== "approved") {
      const approve = make("button", "button secondary", "Approve");
      approve.type = "button";
      approve.setAttribute("aria-label", `Approve case: ${item.input}`);
      approve.dataset.action = "approve";
      approve.dataset.id = item.id;
      actions.append(approve);
    }
    if (item.review_status !== "rejected") {
      const reject = make("button", "button secondary", "Reject");
      reject.type = "button";
      reject.setAttribute("aria-label", `Reject case: ${item.input}`);
      reject.dataset.action = "reject";
      reject.dataset.id = item.id;
      actions.append(reject);
    }
    top.append(actions);
    card.append(top);
    container.append(card);
  }
}

function formatMetric(metric, percentage = true) {
  if (!metric || metric.status !== "available" || metric.value === null) return "Insufficient data";
  return percentage ? `${(metric.value * 100).toFixed(1)}%` : metric.value.toFixed(3);
}

function metricCard(title, value, note) {
  const card = make("div", "metric-card");
  card.append(make("span", "", title), make("strong", "", value), make("small", "", note));
  return card;
}

function renderActiveRun() {
  const run = state.activeRun;
  const cards = byId("metric-cards");
  const modelMetrics = byId("model-metrics");
  const results = byId("results-list");
  const exportJson = byId("export-run-json");
  const exportCsv = byId("export-run-csv");
  if (!run) {
    byId("results-heading").textContent = "Results overview";
    cards.replaceChildren(
      metricCard("Approved test cases", String(state.suite?.cases.filter((item) => item.review_status === "approved").length || 0), "Human-reviewed ground truth"),
      metricCard("Selected run", "No run yet", "Run approved cases to compare models"),
      metricCard("Model disagreement", "—", "Agreement is not a truth score"),
      metricCard("API errors", "—", "Errors are never hidden"),
    );
    modelMetrics.replaceChildren();
    addEmpty(results, "No evaluation results yet. Approve test cases, choose one or more models, and start a run.");
    exportJson.hidden = true;
    exportCsv.hidden = true;
    return;
  }
  byId("results-heading").textContent = `Run v${run.version} · ${new Date(run.created_at).toLocaleString()}`;
  exportJson.href = `/api/runs/${encodeURIComponent(run.id)}/export?format=json`;
  exportCsv.href = `/api/runs/${encodeURIComponent(run.id)}/export?format=csv`;
  exportJson.hidden = false;
  exportCsv.hidden = false;
  const errors = run.cases.reduce((count, item) => count + item.results.filter((result) => result.status !== "success").length, 0);
  cards.replaceChildren(
    metricCard("Evaluated cases", String(run.cases.length), "Approved at run time"),
    metricCard("Models", String(run.model_ids.length), "Exact provider model IDs"),
    metricCard("Model disagreement", run.disagreement.status === "available" ? `${(run.disagreement.value * 100).toFixed(1)}%` : "Insufficient data", `${run.disagreement.sample_size} comparable cases`),
    metricCard("API / response errors", String(errors), "Per-model, per-case failures"),
  );
  renderModelMetrics(run, modelMetrics);
  renderRunCases(run, results);
}

function renderModelMetrics(run, container) {
  container.replaceChildren();
  for (const [modelId, item] of Object.entries(run.models)) {
    const card = make("div", "model-metric-card");
    const title = make("h4");
    title.append(document.createTextNode(item.provider));
    title.append(make("span", "", modelId));
    const metrics = item.metrics;
    const mini = make("div", "mini-metrics");
    const samples = metrics.accuracy.sample_size;
    const fields = [
      ["Accuracy", formatMetric(metrics.accuracy), `${samples} reviewed predictions`],
      ["Brier (correctness)", formatMetric(metrics.brier_score, false), `${metrics.brier_score.sample_size} confidence values`],
      ["ECE", formatMetric(metrics.ece), `${metrics.ece.sample_size} reviewed predictions`],
      ["Avg latency", metrics.average_latency_ms === null ? "—" : `${metrics.average_latency_ms} ms`, `${metrics.latency_sample_size} calls`],
      ["API errors", String(metrics.api_errors), `${metrics.result_sample_size} model-case calls`],
    ];
    for (const [label, value, hint] of fields) {
      const block = make("span");
      block.append(make("span", "", label), make("b", "", value), make("span", "", hint));
      mini.append(block);
    }
    card.append(title, mini);
    const edgeRows = Object.entries(metrics.edge_case_errors);
    if (edgeRows.length) {
      const edgeWrap = make("div", "table-wrap");
      const edgeTable = make("table");
      const edgeHead = make("tr");
      for (const column of ["Edge-case type", "Errors", "Error rate", "n"]) edgeHead.append(make("th", "", column));
      const edgeThead = make("thead");
      edgeThead.append(edgeHead);
      const edgeBody = make("tbody");
      for (const [edge, values] of edgeRows) {
        const row = make("tr");
        row.append(
          make("td", "", edge),
          make("td", "", String(values.errors)),
          make("td", "", `${(values.error_rate * 100).toFixed(1)}%`),
          make("td", "", String(values.sample_size)),
        );
        edgeBody.append(row);
      }
      edgeTable.append(edgeThead, edgeBody);
      edgeWrap.append(edgeTable);
      card.append(edgeWrap);
    }
    const labelNames = Object.keys(metrics.per_label);
    if (labelNames.length) {
      const wrap = make("div", "table-wrap");
      const table = make("table");
      const header = make("tr");
      for (const name of ["Label", "Precision", "Recall", "F1", "n"]) header.append(make("th", "", name));
      const thead = make("thead");
      thead.append(header);
      const tbody = make("tbody");
      for (const label of labelNames) {
        const row = make("tr");
        row.append(make("td", "", label));
        for (const field of ["precision", "recall", "f1"]) {
          row.append(make("td", "", formatMetric(metrics.per_label[label][field])));
        }
        row.append(make("td", "", String(metrics.per_label[label].sample_size)));
        tbody.append(row);
      }
      table.append(thead, tbody);
      wrap.append(table);
      card.append(wrap);
    }
    const confusion = make("div", "table-wrap");
    const table = make("table");
    const labels = Object.keys(metrics.confusion_matrix);
    const predictionLabels = labels.length ? Object.keys(metrics.confusion_matrix[labels[0]]) : [];
    const header = make("tr");
    header.append(make("th", "", "Actual ↓ / Predicted →"));
    for (const label of predictionLabels) header.append(make("th", "", label));
    const thead = make("thead");
    thead.append(header);
    const tbody = make("tbody");
    for (const expected of labels) {
      const row = make("tr");
      row.append(make("th", "", expected));
      for (const predicted of predictionLabels) row.append(make("td", "", String(metrics.confusion_matrix[expected][predicted])));
      tbody.append(row);
    }
    table.append(thead, tbody);
    confusion.append(table);
    card.append(confusion);
    container.append(card);
  }
}

function caseResultStatus(item) {
  if (item.review_status !== "approved") return "needs_review";
  if (item.results.some((result) => result.status !== "success")) return "api_error";
  if (item.consensus.status === "disagreement") return "disagreement";
  if (item.consensus.status === "uncertain" || item.results.some((result) => result.abstain)) return "uncertain";
  return item.consensus.label === item.expected_label ? "correct" : "incorrect";
}

function renderRunCases(run, container) {
  const filtered = run.cases.filter((item) => state.runFilter === "all" || caseResultStatus(item) === state.runFilter);
  if (!filtered.length) {
    addEmpty(container, run.cases.length ? "No results match this filter." : "This run has no result rows.");
    return;
  }
  container.replaceChildren();
  for (const item of filtered) {
    const card = make("article", "result-card");
    const top = make("div", "result-top");
    const details = make("div");
    details.append(make("h4", "", item.input));
    const meta = make("div", "result-meta");
    meta.append(
      make("span", "", `Expected: ${item.expected_label || "Unassigned"}`),
      make("span", "", "·"),
      make("span", "", `Consensus: ${item.consensus.label || "—"}`),
      make("span", "", "·"),
      statusChip(item.consensus.status, item.consensus.status === "agreed" ? "unanimous" : item.consensus.status),
      statusChip(caseResultStatus(item)),
    );
    if (item.consensus.agreement_pct !== null) {
      meta.append(make("span", "", `Vote share ${item.consensus.agreement_pct.toFixed(1)}% (${item.consensus.sample_size} predictions)`));
    }
    details.append(meta);
    top.append(details);
    card.append(top);
    const predictions = make("div", "prediction-grid");
    for (const result of item.results) {
      const prediction = make("div", `prediction ${result.status === "success" ? "" : "error"}`);
      prediction.append(make("strong", "", `${result.provider} · ${result.model_id}`));
      if (result.status === "success") {
        prediction.append(
          make("p", "", result.abstain ? "Abstained / uncertain" : `Prediction: ${result.predicted_label}`),
          make("p", "", result.explanation),
          make("small", "", `Confidence ${Number(result.confidence).toFixed(2)} · ${result.latency_ms ?? "—"} ms`),
        );
      } else {
        prediction.append(make("p", "", result.error_message || "Request failed."));
        prediction.append(make("small", "", `${result.status} · ${result.latency_ms ?? "—"} ms`));
      }
      predictions.append(prediction);
    }
    card.append(predictions);
    container.append(card);
  }
}

async function refreshSuite() {
  if (!state.suite) return;
  await loadSuites(state.suite.id);
}

function startNewSuite() {
  byId("suite-editor-title").textContent = "Create a test suite";
  byId("suite-form-name").value = "Support request triage";
  byId("suite-form-task").value = "Classify incoming customer support requests by their primary topic.";
  byId("suite-form-labels").value = "billing\ntechnical\naccount\nshipping";
  byId("suite-form-rules").value = "";
  byId("suite-editor").open = true;
  showError("suite-form-error", "");
  byId("suite-form-name").focus();
}

byId("new-suite-button").addEventListener("click", startNewSuite);
byId("empty-create-button").addEventListener("click", startNewSuite);
byId("edit-suite-button").addEventListener("click", () => {
  byId("suite-editor-title").textContent = "Edit suite setup";
  byId("suite-editor").open = true;
  byId("suite-form-name").focus();
});
byId("cancel-suite-edit").addEventListener("click", () => { byId("suite-editor").open = false; });

byId("suite-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("suite-form-error", "");
  let rules = {};
  try {
    const raw = byId("suite-form-rules").value.trim();
    rules = raw ? JSON.parse(raw) : {};
    if (!rules || Array.isArray(rules) || typeof rules !== "object") throw new Error("Rules must be a JSON object.");
    const payload = {
      name: byId("suite-form-name").value,
      task_description: byId("suite-form-task").value,
      labels: byId("suite-form-labels").value.split("\n").map((label) => label.trim()).filter(Boolean),
      validation_rules: rules,
    };
    const isEditing = state.suite && byId("suite-editor-title").textContent.startsWith("Edit");
    const result = await request(isEditing ? `/api/suites/${encodeURIComponent(state.suite.id)}` : "/api/suites", {
      method: isEditing ? "PATCH" : "POST",
      body: JSON.stringify(payload),
    });
    byId("suite-editor").open = false;
    await loadSuites(result.id);
  } catch (error) {
    showError("suite-form-error", error.message);
  }
});

byId("case-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("case-form-error", "");
  try {
    await request(`/api/suites/${encodeURIComponent(state.suite.id)}/cases`, {
      method: "POST",
      body: JSON.stringify({
        input: byId("case-input").value,
        expected_label: byId("case-label").value || null,
        source_type: "manual",
        notes: byId("case-notes").value || null,
      }),
    });
    byId("case-form").reset();
    await refreshSuite();
  } catch (error) {
    showError("case-form-error", error.message);
  }
});

byId("generate-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  showError("case-form-error", "");
  try {
    const result = await request(`/api/suites/${encodeURIComponent(state.suite.id)}/generate`, {
      method: "POST",
      body: JSON.stringify({ per_label: Number(byId("generate-count").value) }),
    });
    await refreshSuite();
    byId("case-count").textContent = `${state.suite.cases.length} cases · ${result.created} generated`;
  } catch (error) {
    showError("case-form-error", error.message);
  } finally {
    button.disabled = false;
  }
});

byId("import-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("import-error", "");
  byId("import-feedback").textContent = "";
  const file = byId("import-file").files[0];
  if (!file) {
    showError("import-error", "Choose a CSV or JSON file first.");
    return;
  }
  if (file.size > 2 * 1024 * 1024) {
    showError("import-error", "File must be 2 MB or smaller.");
    return;
  }
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["csv", "json"].includes(extension)) {
    showError("import-error", "Choose a .csv or .json file.");
    return;
  }
  const button = byId("import-button");
  button.disabled = true;
  button.textContent = "Importing…";
  try {
    const result = await request(`/api/suites/${encodeURIComponent(state.suite.id)}/cases/import`, {
      method: "POST",
      headers: { "Content-Type": extension === "csv" ? "text/csv" : "application/json" },
      body: await file.text(),
    });
    await refreshSuite();
    byId("import-file").value = "";
    const summary = `${result.imported} imported · ${result.duplicates} duplicates flagged · ${result.invalid} need validation fixes · ${result.rejected} rejected`;
    byId("import-feedback").textContent = `${summary}. Imported cases remain Needs Review. Labels must match this suite's labels (capitalization is ignored).`;
    if (result.errors.length) {
      const firstErrors = result.errors.slice(0, 5).map((item) => `Row ${item.row}: ${item.error}`).join(" ");
      showError("import-error", `${firstErrors}${result.errors.length > 5 ? ` Plus ${result.errors.length - 5} more row errors.` : ""}`);
    }
  } catch (error) {
    showError("import-error", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Import cases";
  }
});

byId("cases-list").addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const item = state.suite.cases.find((entry) => entry.id === button.dataset.id);
  if (!item) return;
  if (button.dataset.action === "edit") {
    byId("edit-case-id").value = item.id;
    byId("edit-case-input").value = item.input;
    byId("edit-case-notes").value = item.notes || "";
    fillLabelSelect(byId("edit-case-label"), state.suite.labels, item.expected_label || "");
    showError("edit-case-error", "");
    byId("case-edit-dialog").showModal();
    return;
  }
  button.disabled = true;
  showError("review-error", "");
  try {
    await request(`/api/cases/${encodeURIComponent(item.id)}/review`, {
      method: "POST",
      body: JSON.stringify({ status: button.dataset.action === "approve" ? "approved" : "rejected" }),
    });
    await refreshSuite();
  } catch (error) {
    button.disabled = false;
    showError("review-error", error.message);
  }
});

byId("case-edit-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("edit-case-error", "");
  try {
    await request(`/api/cases/${encodeURIComponent(byId("edit-case-id").value)}`, {
      method: "PATCH",
      body: JSON.stringify({
        input: byId("edit-case-input").value,
        expected_label: byId("edit-case-label").value || null,
        notes: byId("edit-case-notes").value || null,
      }),
    });
    byId("case-edit-dialog").close();
    await refreshSuite();
  } catch (error) {
    showError("edit-case-error", error.message);
  }
});
byId("close-edit-case").addEventListener("click", () => byId("case-edit-dialog").close());

byId("run-button").addEventListener("click", async () => {
  showError("run-error", "");
  const selected = [...document.querySelectorAll('input[name="models"]:checked')].map((checkbox) => checkbox.value);
  if (!selected.length) {
    showError("run-error", "Select at least one exact model ID to run.");
    return;
  }
  const button = byId("run-button");
  button.disabled = true;
  button.textContent = "Running approved cases…";
  try {
    const run = await request(`/api/suites/${encodeURIComponent(state.suite.id)}/runs`, {
      method: "POST",
      body: JSON.stringify({ model_ids: selected }),
    });
    state.activeRun = run;
    state.runFilter = "all";
    state.suite.runs = [
      { id: run.id, version: run.version, model_ids: run.model_ids, created_at: run.created_at },
      ...(state.suite.runs || []).filter((saved) => saved.id !== run.id),
    ];
    byId("result-filter").value = "all";
    renderRunHistory();
    renderActiveRun();
    byId("results-heading").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showError("run-error", error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Run approved cases";
  }
});

function renderRunHistory() {
  const runs = state.suite?.runs || [];
  byId("run-history-wrap").hidden = !runs.length;
  if (!runs.length) return;
  const select = byId("run-history");
  select.replaceChildren();
  for (const run of runs) {
    const option = make("option", "", `Run v${run.version} · ${new Date(run.created_at).toLocaleString()}`);
    option.value = run.id;
    select.append(option);
  }
  select.value = state.activeRun?.id || runs[0].id;
  if (!state.activeRun) loadRun(select.value).catch((error) => showError("run-error", error.message));
}

async function loadRun(id) {
  state.activeRun = await request(`/api/runs/${encodeURIComponent(id)}`);
  renderActiveRun();
}

byId("run-history").addEventListener("change", (event) => loadRun(event.target.value).catch((error) => showError("run-error", error.message)));
byId("case-filter").addEventListener("change", (event) => {
  state.caseFilter = event.target.value;
  renderCases();
});
byId("result-filter").addEventListener("change", (event) => {
  state.runFilter = event.target.value;
  if (state.activeRun) renderRunCases(state.activeRun, byId("results-list"));
});

async function init() {
  try {
    await loadConfig();
    await loadSuites();
  } catch (error) {
    byId("empty-state").replaceChildren(
      make("h2", "", "Could not load InnerSight AI"),
      make("p", "", error.message),
      make("p", "muted", "Check the server output and reload this page."),
    );
  }
}

init();
