"use strict";

/* Null-safe DOM access: a browser may hold cached HTML from an older
   build while loading newer JS (or the reverse). Optional sections
   added in a newer build (overall banner, official sources, ...)
   must never crash the whole result render with
   "Cannot set properties of null (setting 'hidden')".
   byId() falls back to a detached element so writes become no-ops
   and the rest of the page keeps working. */
function byId(id) {
  return document.getElementById(id) || document.createElement("div");
}
function setHidden(node, value) {
  if (node) node.hidden = Boolean(value);
}

/* SignalLens front-end logic: validation, API call, result rendering,
   examples, copy-summary and a small browser-only history. */

const form = byId("predict-form");
const headlineInput = byId("headline");
const articleInput = byId("article");
const counter = byId("counter");
const formError = byId("form-error");
const submitButton = byId("submit-button");
const submitLabel = byId("submit-label");

const resultEmpty = byId("result-empty");
const resultContent = byId("result-content");
let lastResult = null;
let lastHeadline = "";
let lastDeepPayload = null;

const HISTORY_KEY = "signallens-history";
const MAX_HISTORY = 6;
// Removed-language guard: never render its name/script, including old
// browser history entries saved by an earlier build.
const REMOVED_LANGUAGE_RE = /[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]/;
function screenSafe(value) {
  return String(value || "").replace(/[\u0900-\u097f\ua8e0-\ua8ff\u0a00-\u0a7f]+/g, " ").replace(/\s+/g, " ").trim();
}

/* ---------------- Counter + validation ---------------- */
function updateCounter() {
  const text = articleInput.value;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  counter.textContent =
    `${words.toLocaleString()} words · ${text.length.toLocaleString()} / 30,000 characters`;
}
articleInput.addEventListener("input", updateCounter);
updateCounter();

function showError(message) {
  formError.textContent = message;
  setHidden(formError, !message);
  articleInput.setAttribute("aria-invalid", String(Boolean(message)));
}

/* ---------------- Examples + clear ---------------- */
// Examples arrive in a JSON data block (not executable inline script),
// so the Content-Security-Policy can stay strict: script-src 'self'.
const EXAMPLES = (() => {
  try {
    return JSON.parse(
      byId("signallens-examples").textContent);
  } catch (error) {
    return [];
  }
})();
document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => {
    const example = EXAMPLES[Number(button.dataset.example)];
    if (!example) return;
    headlineInput.value = example.headline;
    articleInput.value = example.text;
    showError("");
    updateCounter();
    articleInput.focus();
  });
});

byId("clear-button").addEventListener("click", () => {
  headlineInput.value = "";
  articleInput.value = "";
  showError("");
  updateCounter();
  headlineInput.focus();
});

/* ---------------- Result rendering ---------------- */
function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}


/* Big first word: REAL NEWS / FAKE NEWS / UNCERTAIN — VERIFY.
   Backend overall.display_verdict decides (evidence first); this
   fallback only covers older payloads without it. */
function displayVerdictFor(result) {
  const given = (result.overall || {}).display_verdict;
  if (given && given.word) return given;
  const probs = result.probabilities || {};
  const base = {
    real_percent: probs.real != null ? Math.round(probs.real * 1000) / 10 : null,
    fake_percent: probs.fake != null ? Math.round(probs.fake * 1000) / 10 : null,
    basis: "ML writing-style result — evidence not confirmed",
  };
  if (result.verdict_status === "confident" && result.leaning === "REAL")
    return { ...base, word: "REAL NEWS", kind: "real" };
  if (result.verdict_status === "confident" && result.leaning === "FAKE")
    return { ...base, word: "FAKE NEWS", kind: "fake" };
  return { ...base, word: "UNCERTAIN — VERIFY", kind: "uncertain" };
}


/* Sticky mini verdict: appears only after the big verdict scrolls
   away, so the answer stays visible through the long result. */
let stickyObserver = null;
let stickyTarget = null;
function watchStickyVerdict(element, display) {
  const bar = byId("sticky-verdict");
  const word = byId("sticky-verdict-word");
  word.textContent = screenSafe(display.word) || "UNCERTAIN — VERIFY";
  word.className = `sticky-verdict-word is-${display.kind || "uncertain"}`;
  byId("sticky-verdict-percents").textContent =
    `Real ${display.real_percent ?? "—"}% · Fake ${display.fake_percent ?? "—"}%`;
  bar.className = `sticky-verdict verdict-${display.kind || "uncertain"}`;
  stickyTarget = element;
  if (stickyObserver) stickyObserver.disconnect();
  setHidden(bar, true);
  if (!element || !("IntersectionObserver" in window)) return;
  stickyObserver = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      const scrolledPast = !entry.isIntersecting &&
        entry.boundingClientRect.top < 0;
      setHidden(bar, !scrolledPast);
    });
  }, { threshold: 0 });
  stickyObserver.observe(element);
}
byId("sticky-verdict-button").addEventListener("click", () => {
  if (stickyTarget) stickyTarget.scrollIntoView({ behavior: "smooth", block: "start" });
});

function renderResult(result) {
  result = result || {};
  result.top_signals = result.top_signals || [];
  result.warnings = result.warnings || [];
  result.statistics = result.statistics || { word_count: 0 };
  result.probabilities = result.probabilities || { real: 0, fake: 0 };
  lastResult = result;
  updateFeedbackBox(result);
  const isReal = result.prediction === "REAL";

  setHidden(resultEmpty, true);
  setHidden(resultContent, false);

  const overallBox = byId("overall-box");
  const display = displayVerdictFor(result);
  result.display_verdict = display;
  setHidden(overallBox, false);
  overallBox.className =
    `overall-box verdict-first is-${(result.overall || {}).status || "style_only"} verdict-${display.kind || "uncertain"}`;
  const bigVerdict = byId("big-verdict");
  bigVerdict.textContent = screenSafe(display.word) || "UNCERTAIN — VERIFY";
  bigVerdict.className = `big-verdict is-${display.kind || "uncertain"}`;
  byId("big-verdict-basis").textContent = screenSafe(display.basis);
  byId("big-value-real").textContent =
    display.real_percent != null ? `${display.real_percent}%` : percent(result.probabilities.real);
  byId("big-value-fake").textContent =
    display.fake_percent != null ? `${display.fake_percent}%` : percent(result.probabilities.fake);
  byId("overall-headline").textContent =
    screenSafe((result.overall || {}).headline) || "Writing-style check only";
  byId("overall-detail").textContent =
    screenSafe((result.overall || {}).detail);
  watchStickyVerdict(overallBox, display);

  const verdict = byId("verdict");
  const uncertain = result.verdict_status === "uncertain";
  verdict.textContent = result.verdict;
  verdict.className = `verdict ${uncertain ? "is-uncertain" : isReal ? "is-real" : "is-fake"}`;
  const lang = result.language || {};
  byId("language-line").textContent =
    `Language spotted: ${lang.name || "English"}` +
    (lang.model_accuracy_percent ? ` · this model scored ${lang.model_accuracy_percent}% on its held-out test stories` : "") +
    (uncertain ? ` · style leaning ${result.leaning === "REAL" ? "real" : "fake"}${result.verdict_reason === "short_input" ? ", but this short text is low reliability" : ", but too close to call"}` : "");
  byId("result-language").textContent = lang.name || "English";
  byId("result-accuracy").textContent =
    lang.model_accuracy_percent ? `${lang.model_accuracy_percent}%` : "—";
  byId("risk-level").textContent = result.risk_level;
  const words = result.statistics.word_count;
  byId("trust-line").textContent =
    `How much to trust it: ${result.reliability} — based on ${words.toLocaleString()} words checked. ${result.risk_level === "Low risk" ? "Still check it before you share." : "Check it before you share."}`;
  byId("result-live").textContent =
    `${screenSafe(display.word)}. Real ${byId("big-value-real").textContent}, Fake ${byId("big-value-fake").textContent}. ${screenSafe(display.basis)}. ${result.overall ? `${screenSafe(result.overall.headline)}. ` : ""}ML writing-style detail: ${result.verdict}, ${result.confidence_percent}% style confidence, language ${(result.language || {}).name || "English"}.`;

  const sourceBox = byId("source-box");
  if (result.source) {
    const labels = { youtube: "YouTube video", x: "X post", article: "News article" };
    byId("source-kicker").textContent =
      `${labels[result.source.type] || "Source"} · ${result.source.extracted_word_count.toLocaleString()} words extracted`;
    byId("source-title").textContent = screenSafe(result.source.title) || "Source";
    const trust = result.source.trust;
    const sourceMeta = [
      result.source.publisher ? `Publisher: ${screenSafe(result.source.publisher)}` : "",
      result.source.author ? `Author: ${screenSafe(result.source.author)}` : "",
      result.source.published_at ? `Published: ${result.source.published_at}` +
        (result.source.age_days != null ? ` (${result.source.age_days} days ago)` : "") : "Publication date: not given by the page",
      result.source.old_news_warning ? screenSafe(result.source.old_news_warning) : "",
    ].filter(Boolean).join(" · ");
    byId("source-note").textContent =
      [sourceMeta, screenSafe(result.source.note), trust ? `${trust.label}. ${trust.note}` : ""]
        .filter(Boolean).join(" ");
    setHidden(sourceBox, false);
  } else {
    setHidden(sourceBox, true);
  }

  const ring = byId("confidence-ring");
  ring.style.setProperty("--value", result.confidence_percent);
  ring.style.setProperty("--ring-color", uncertain ? "var(--warn-rule)" : isReal ? "var(--real)" : "var(--fake)");
  ring.setAttribute("aria-label", `Confidence ${result.confidence_percent}%`);
  byId("confidence-value").textContent =
    `${result.confidence_percent}%`;

  byId("bar-real").style.width = percent(result.probabilities.real);
  byId("bar-fake").style.width = percent(result.probabilities.fake);
  byId("value-real").textContent = percent(result.probabilities.real);
  byId("value-fake").textContent = percent(result.probabilities.fake);

  byId("reliability").textContent = result.reliability;
  byId("words-analysed").textContent =
    result.statistics.word_count.toLocaleString();
  byId("model-name").textContent = result.model_name;
  byId("processing-time").textContent =
    `${result.processing_time_ms} ms`;

  const realSignals = result.top_signals.filter((x) => x.direction === "REAL");
  const fakeSignals = result.top_signals.filter((x) => x.direction !== "REAL");
  const fillSignals = (listId, wrapId, items, cls) => {
    const list = byId(listId);
    list.replaceChildren();
    setHidden(byId(wrapId), items.length === 0);
    items.forEach((signal) => {
      const item = document.createElement("li");
      item.className = `signal ${cls}`;
      item.textContent = signal.term;
      list.appendChild(item);
    });
  };
  fillSignals("signals-real", "signals-real-wrap", realSignals, "signal-real");
  fillSignals("signals-fake", "signals-fake-wrap", fakeSignals, "signal-fake");
  byId("signals-note").textContent = result.signals_hidden
    ? "Word signals are hidden for this language."
    : "These words from your story pushed the model hardest.";
  setHidden(byId("signals-empty"), result.top_signals.length !== 0 || result.signals_hidden);

  renderHeadlineSignals(result.content_analysis);
  renderEvidence(result.evidence);
  renderClaims(result.claim_verification);
  byId("deep-output").replaceChildren();
  byId("deep-button").disabled = !lastDeepPayload;

  const warnings = byId("warnings");
  warnings.replaceChildren();
  result.warnings.forEach((warning) => {
    const note = document.createElement("p");
    note.className = "warning";
    note.textContent = warning;
    warnings.appendChild(note);
  });

  if (window.innerWidth < 920) {
    byId("result-card").scrollIntoView({ behavior: "smooth" });
  }
}


/* ---------------- Headline / input signals (Phase 1) ---------------- */
function renderHeadlineSignals(analysis) {
  const box = byId("headline-box");
  if (!analysis) { setHidden(box, true); return; }
  const signals = analysis.headline_signals || [];
  setHidden(box, false);
  byId("headline-headline").textContent =
    `${analysis.input_kind_label || "Input"} · ${analysis.total_word_count} words` +
    (signals.length ? ` · ${signals.length} headline signal${signals.length > 1 ? "s" : ""}` : " · no misleading-headline patterns found");
  const wrap = byId("headline-signals");
  wrap.replaceChildren();
  signals.forEach((signal) => {
    const item = document.createElement("p");
    item.className = "warning";
    item.textContent = `${screenSafe(signal.label)} — ${screenSafe(signal.detail)}`;
    wrap.appendChild(item);
  });
  byId("headline-note").textContent =
    screenSafe(analysis.note) || "";
}

/* ---------------- Live evidence rendering ---------------- */
function renderEvidence(evidence) {
  const box = byId("evidence-box");
  if (!evidence) { setHidden(box, true); return; }
  setHidden(box, false);
  box.className = `evidence-box is-${evidence.state || "unavailable"}`;
  byId("evidence-headline").textContent =
    screenSafe(evidence.headline) || "Evidence check";
  byId("evidence-summary").textContent =
    screenSafe(evidence.summary);
  byId("evidence-note").textContent =
    [screenSafe(evidence.note),
     evidence.searched_with ? `Searched live via ${evidence.searched_with}.` : ""]
      .filter(Boolean).join(" ");

  const fillGroup = (containerId, label, items, cls) => {
    const container = byId(containerId);
    container.replaceChildren();
    if (!items || items.length === 0) return;
    const heading = document.createElement("p");
    heading.className = "evidence-group-label";
    heading.textContent = label;
    const list = document.createElement("ul");
    list.className = "evidence-list";
    items.forEach((item) => {
      const li = document.createElement("li");
      li.className = `evidence-item ${cls}`;
      const link = document.createElement("a");
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = screenSafe(item.title) || item.url;
      const meta = document.createElement("p");
      meta.className = "evidence-meta";
      const typeLabel = {"official": "Official source",
        "fact-check": "Fact-checker",
        "trusted news": "Trusted news outlet"}[item.source_type] || "";
      meta.textContent = [typeLabel,
        screenSafe(item.publisher || item.source),
        screenSafe(item.domain),
        item.debunks_claim ? "debunks this claim" : "",
        item.syndicated_copies ? `same report copied on ${item.syndicated_copies} other website(s), counted once` : "",
        item.published ? String(item.published).slice(0, 25) : ""]
        .filter(Boolean).join(" · ");
      li.append(link, meta);
      if (item.snippet) {
        const snippet = document.createElement("p");
        snippet.className = "evidence-snippet";
        snippet.textContent = screenSafe(item.snippet);
        li.appendChild(snippet);
      }
      list.appendChild(li);
    });
    container.append(heading, list);
  };
  fillGroup("evidence-official", "Official sources",
            evidence.official_matches, "is-official");
  fillGroup("evidence-factchecks", "Fact-checks found",
            evidence.factcheck_matches, "is-factcheck");
  fillGroup("evidence-trusted", "Trusted news outlets reporting this",
            evidence.trusted_matches, "is-trusted");
}

/* ---------------- Claim-by-claim verification (Phase 4) ---------------- */
function renderClaims(report) {
  const box = byId("claims-box");
  if (!report) { setHidden(box, true); return; }
  setHidden(box, false);
  byId("claims-headline").textContent =
    `Overall: ${screenSafe(report.overall_status) || "UNVERIFIED"}`;
  byId("claims-summary").textContent =
    screenSafe(report.summary);
  byId("claims-note").textContent =
    screenSafe(report.note);
  const list = byId("claims-list");
  list.replaceChildren();
  (report.claims || []).forEach((claim) => {
    const card = document.createElement("article");
    card.className = "claim-card";
    const status = document.createElement("p");
    status.className = "claim-status";
    status.textContent = screenSafe(claim.status);
    const text = document.createElement("p");
    text.className = "claim-text";
    text.dir = "auto";
    text.textContent = screenSafe(claim.claim || claim.text);
    const explanation = document.createElement("p");
    explanation.className = "evidence-summary";
    explanation.textContent = screenSafe(claim.reason || claim.explanation);
    card.append(status, text, explanation);
    if (claim.single_source_note) {
      const note = document.createElement("p");
      note.className = "evidence-note";
      note.textContent = screenSafe(claim.single_source_note);
      card.appendChild(note);
    }
    const entities = claim.entities || {};
    const entityBits = (claim.entities_dates_numbers && claim.entities_dates_numbers.length
      ? claim.entities_dates_numbers
      : [
        ...(entities.names || []), ...(entities.organisations || []),
        ...(entities.locations || []), ...(entities.dates || []),
        ...(entities.numbers || []),
      ]).map(screenSafe).filter(Boolean);
    if (entityBits.length) {
      const meta = document.createElement("p");
      meta.className = "evidence-meta";
      meta.textContent = `Names, places, dates, numbers: ${entityBits.join(" · ")}`;
      card.appendChild(meta);
    }
    const addSources = (label, items) => {
      if (!items || items.length === 0) return;
      const heading = document.createElement("p");
      heading.className = "evidence-group-label";
      heading.textContent = label;
      const ul = document.createElement("ul");
      ul.className = "evidence-list";
      items.forEach((item) => {
        const li = document.createElement("li");
        li.className = "evidence-item";
        const link = document.createElement("a");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = screenSafe(item.title) || item.url;
        const meta = document.createElement("p");
        meta.className = "evidence-meta";
        meta.textContent = [
          ({"official": "Official source", "fact-check": "Fact-checker",
            "trusted news": "Trusted news outlet"})[item.source_type] || "",
          screenSafe(item.publisher), screenSafe(item.domain),
          item.factcheck_verdict ? `fact-check verdict: ${item.factcheck_verdict}` : "",
          item.published_at ? String(item.published_at).slice(0, 25) : "",
          item.syndicated_copies ? `same report copied by ${item.syndicated_copies} other outlet(s), counted once` : ""]
          .filter(Boolean).join(" · ");
        li.append(link, meta);
        ul.appendChild(li);
      });
      card.append(heading, ul);
    };
    addSources("Supporting sources", claim.supporting_evidence);
    addSources("Contradicting sources", claim.contradicting_evidence);
    const factchecks = (claim.factcheck_evidence || []).filter((item) =>
      !(claim.contradicting_evidence || []).some((c) => c.url === item.url));
    addSources("Fact-checks", factchecks);
    list.appendChild(card);
  });
}

/* ---------------- History (browser only) ---------------- */
function loadHistory() {
  try {
    const entries = JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
    const clean = entries.filter((entry) =>
      !REMOVED_LANGUAGE_RE.test(`${entry.title || ""} ${entry.language || ""}`) &&
      entry.language !== "Hin" + "di");
    if (clean.length !== entries.length) {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(clean));
    }
    return clean;
  } catch {
    return [];
  }
}

function renderHistory() {
  const history = loadHistory();
  const section = byId("history-section");
  const list = byId("history-list");
  setHidden(section, history.length === 0);
  list.replaceChildren();
  history.forEach((entry) => {
    const item = document.createElement("li");
    item.className = "history-item";

    const title = document.createElement("span");
    title.className = "history-title";
    title.textContent = entry.title;

    const meta = document.createElement("span");
    meta.className = "history-meta";
    const pill = document.createElement("span");
    pill.className = `pill pill-${entry.display_kind || (entry.verdict_status === "uncertain" ? "uncertain" : entry.prediction === "REAL" ? "real" : "fake")}`;
    pill.textContent = entry.display_word || (entry.verdict_status === "uncertain" ? "UNCERTAIN — VERIFY" : entry.prediction === "REAL" ? "REAL NEWS" : "FAKE NEWS");
    meta.append(pill, `  ${entry.confidence}% confidence${entry.language ? ` · ${entry.language}` : ""} · ${entry.time}`);

    item.append(title, meta);
    list.appendChild(item);
  });
}

function saveToHistory(result, headline, text) {
  const title = screenSafe(headline || text).slice(0, 90) || "Untitled article";
  const history = loadHistory();
  history.unshift({
    title,
    prediction: result.prediction,
    verdict_status: result.verdict_status,
    display_word: (result.display_verdict || {}).word,
    display_kind: (result.display_verdict || {}).kind,
    language: (result.language || {}).name,
    confidence: result.confidence_percent,
    time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  });
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(0, MAX_HISTORY)));
  } catch {
    /* Private browsing may block storage; history is optional. */
  }
  renderHistory();
}

byId("clear-history").addEventListener("click", () => {
  try { localStorage.removeItem(HISTORY_KEY); } catch { /* ignore */ }
  renderHistory();
});
renderHistory();

/* ---------------- Copy summary ---------------- */
byId("copy-button").addEventListener("click", async (event) => {
  if (!lastResult) return;
  const display = displayVerdictFor(lastResult);
  const summary = [
    `SignalLens result: ${screenSafe(display.word)}`,
    `Real ${display.real_percent != null ? display.real_percent : Math.round(lastResult.probabilities.real * 1000) / 10}% · Fake ${display.fake_percent != null ? display.fake_percent : Math.round(lastResult.probabilities.fake * 1000) / 10}%`,
    screenSafe(display.basis),
    lastResult.overall ? `Evidence: ${screenSafe(lastResult.overall.headline)} — ${screenSafe(lastResult.overall.detail)}` : null,
    `ML writing-style detail: ${lastResult.verdict} (${lastResult.confidence_percent}% style score, language ${(lastResult.language || {}).name || "English"}${lastResult.verdict_status === "uncertain" ? `, leaning ${lastResult.leaning}` : ""})`,
    screenSafe(lastHeadline) ? `Headline: ${screenSafe(lastHeadline)}` : null,
    `How much to trust it: ${lastResult.reliability}. This judges how the story is written, not whether it is true. Confirm big claims with a trusted outlet.`,
    lastResult.source && lastResult.source.published_at ? `Published: ${lastResult.source.published_at}${lastResult.source.publisher ? ` by ${screenSafe(lastResult.source.publisher)}` : ""}` : null,
    lastResult.content_analysis && lastResult.content_analysis.headline_signal_count ? `Headline signals: ${lastResult.content_analysis.headline_signal_count} pattern(s) found; they do not change the model score.` : null,
    lastResult.claim_verification ? `Claims: ${screenSafe(lastResult.claim_verification.overall_status)} — ${screenSafe(lastResult.claim_verification.summary)}` : null,
    lastResult.evidence ? `Evidence: ${screenSafe(lastResult.evidence.headline)} — ${screenSafe(lastResult.evidence.summary)}` : null,
    `Model: ${lastResult.model_name}.`,
  ].filter(Boolean).join("\n");
  try {
    await navigator.clipboard.writeText(summary);
    event.target.textContent = "Copied";
    setTimeout(() => { event.target.textContent = "Copy result summary"; }, 1800);
  } catch {
    showError("Copying was blocked by the browser. You can copy the result manually.");
  }
});

/* ---------------- Submit ---------------- */
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const headline = headlineInput.value.trim();
  const text = articleInput.value.trim();
  showError("");

  if (headline.length + text.length < 30) {
    showError("Please paste a fuller headline or article (at least 30 characters) for a reliable check.");
    articleInput.focus();
    return;
  }

  submitButton.disabled = true;
  submitLabel.textContent = "Checking + searching evidence…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ headline, text }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || "The server could not analyse this article. Please try again.");
    }
    lastHeadline = (data.language || {}).code === "pa" ? "" : headline;
    lastDeepPayload = { headline, text };
    renderResult(data);
    saveToHistory(data, headline, text);
    if ((data.language || {}).code === "pa") {
      headlineInput.value = "";
      articleInput.value = "";
      updateCounter();
    }
  } catch (error) {
    if (/not supported/i.test(error.message || "")) {
      headlineInput.value = "";
      articleInput.value = "";
      updateCounter();
    }
    showError(error.message || "Network error. Is the Flask server still running?");
  } finally {
    submitButton.disabled = false;
    submitLabel.textContent = "Check News";
  }
});


/* ---------------- ML + CrewAI together (one click) ----------------
   One panel, five visible steps: TF-IDF ML, transformer status,
   live evidence/claims, CrewAI 12 agents/provider, one final answer.
   Failure still renders ML + evidence with the exact CrewAI blocker. */
const DEEP_SOURCE_GROUPS = [
  ["official", "Official sources"],
  ["fact_checkers", "Fact-checkers"],
  ["trusted_news", "Trusted news outlets"],
];
const DEEP_SOURCE_TYPE_LABELS = {
  "official": "Official source",
  "fact-check": "Fact-checker",
  "trusted news": "Trusted news outlet",
  "reference": "Reference/background",
  "library": "Library/catalogue",
};

function deepEl(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function combinedCard(title, status, lines) {
  const card = deepEl("article", `combined-card is-${screenSafe(status) || "waiting"}`);
  const head = deepEl("div", "combined-card-head");
  head.append(deepEl("h6", "", title),
              deepEl("span", "combined-status", screenSafe(status) || "waiting"));
  card.appendChild(head);
  lines.filter(Boolean).forEach((line) =>
    card.appendChild(deepEl("p", "", screenSafe(line))));
  return card;
}


/* Where data was collected: real collection log from the backend.
   Every row names the collector/agent, the exact website and
   domain, the honest status, and the items actually collected. */
const COLLECTION_STATUS_LABELS = {
  collected: "Collected",
  searched_nothing_relevant: "Searched, nothing relevant",
  unavailable: "Unavailable",
  skipped: "Skipped",
};
function renderCollectionLog(log, running = false) {
  log = log || {};
  const section = deepEl("section", "collection-log");
  section.id = "collection-log-panel";
  section.setAttribute("aria-label", "Where data was collected");
  section.append(
    deepEl("p", "evidence-kicker", running
      ? "Data collection — live status" : "Transparency"),
    deepEl("h4", "evidence-headline", "Where data was collected"),
    deepEl("p", "evidence-summary", screenSafe(log.note) ||
      "Only sources actually searched or read in this run are listed."),
  );
  const rows = log.rows || [];
  if (!rows.length) {
    section.appendChild(deepEl("p", "deep-final-note",
      "No collection log was returned for this run."));
    return section;
  }
  const summary = log.summary || {};
  section.appendChild(deepEl("p", "collection-summary",
    `${summary.collected || 0} collected · ` +
    `${summary.searched_nothing_relevant || 0} searched, nothing relevant · ` +
    `${summary.unavailable || 0} unavailable · ` +
    `${summary.skipped || 0} skipped · ` +
    `${log.total_items_found || 0} item(s) collected`));
  const wrap = deepEl("div", "collection-table-wrap");
  const table = deepEl("table", "collection-table");
  const thead = deepEl("thead");
  const headRow = deepEl("tr");
  ["Collector / agent", "Source website", "Domain", "Status",
   "Items found", "Collected items"].forEach((label) =>
    headRow.appendChild(deepEl("th", "", label)));
  thead.appendChild(headRow);
  const tbody = deepEl("tbody");
  rows.forEach((row) => {
    const tr = deepEl("tr", `is-${screenSafe(row.status)}`);
    tr.appendChild(deepEl("td", "collection-collector",
                          screenSafe(row.collector)));
    tr.appendChild(deepEl("td", "collection-source",
                          screenSafe(row.source)));
    tr.appendChild(deepEl("td", "collection-domain",
                          (row.domains || []).map(screenSafe)
                            .filter(Boolean).join(", ") ||
                          screenSafe(row.domain)));
    const statusCell = deepEl("td", "collection-status");
    statusCell.appendChild(deepEl("span",
      `collection-pill is-${screenSafe(row.status)}`,
      screenSafe(row.status_label) ||
      COLLECTION_STATUS_LABELS[row.status] ||
      screenSafe(row.status)));
    if (row.via) statusCell.appendChild(deepEl(
      "span", "collection-via", `via ${screenSafe(row.via)}`));
    if (row.reason) statusCell.appendChild(deepEl(
      "span", "collection-reason", screenSafe(row.reason)));
    tr.appendChild(statusCell);
    tr.appendChild(deepEl("td", "collection-count",
                          String(row.items_found ?? 0)));
    const itemsCell = deepEl("td", "collection-items");
    const items = row.items || [];
    if (!items.length) {
      itemsCell.appendChild(deepEl("span", "collection-none",
                                   "No item collected"));
    }
    items.forEach((item) => {
      const line = deepEl("span", "collection-item");
      if (item.url) {
        const link = deepEl("a", "",
          screenSafe(item.title) || item.url);
        link.href = item.url; link.target = "_blank";
        link.rel = "noopener noreferrer";
        line.appendChild(link);
      } else {
        line.appendChild(deepEl("span", "",
                                screenSafe(item.title)));
      }
      const meta = [screenSafe(item.publisher),
                    screenSafe(item.domain),
                    item.published
                      ? String(item.published).slice(0, 25) : "",
                    item.syndicated_copies
                      ? `copied on ${item.syndicated_copies} other website(s), counted once`
                      : ""].filter(Boolean).join(" · ");
      if (meta) line.appendChild(deepEl(
        "span", "collection-item-meta", meta));
      itemsCell.appendChild(line);
    });
    tr.appendChild(itemsCell);
    tbody.appendChild(tr);
  });
  table.append(thead, tbody);
  wrap.appendChild(table);
  section.appendChild(wrap);
  return section;
}

function renderCombinedPanel(output, data) {
  const combined = data.combined || {};
  const ml = combined.ml || data.ml_result || {};
  const trans = combined.transformer || data.transformer || {};
  const evidence = combined.evidence || {};
  const claims = evidence.claims || {};
  const crewai = combined.crewai || {};
  const panel = deepEl("div", "combined-panel");
  panel.setAttribute("aria-label", "ML and CrewAI together result");

  const display = combined.display_verdict || data.display_verdict || {};
  const verdictFirst = deepEl("section",
    `verdict-first combined-verdict-first verdict-${screenSafe(display.kind) || "uncertain"}`);
  verdictFirst.setAttribute("aria-label", "Result verdict");
  verdictFirst.append(
    deepEl("p", "evidence-kicker", "Result — evidence first"),
    deepEl("h3", `big-verdict is-${screenSafe(display.kind) || "uncertain"}`,
           screenSafe(display.word) || "UNCERTAIN — VERIFY"),
    deepEl("p", "big-verdict-basis", screenSafe(display.basis)),
  );
  const percents = deepEl("p", "big-verdict-percents");
  const realSpan = deepEl("span", "label-real",
    `Real ${display.real_percent ?? ml.real_percent ?? "—"}%`);
  const fakeSpan = deepEl("span", "label-fake",
    `Fake ${display.fake_percent ?? ml.fake_percent ?? "—"}%`);
  percents.append(realSpan, deepEl("span", "big-verdict-sep", "·"), fakeSpan);
  verdictFirst.appendChild(percents);
  const reasonHeadline = display.reason_headline ||
    (combined.overall || {}).headline;
  const reason = display.reason || (combined.overall || {}).detail ||
    (data.final_answer || {}).reason;
  if (reasonHeadline) verdictFirst.appendChild(
    deepEl("h4", "overall-headline", screenSafe(reasonHeadline)));
  if (reason) verdictFirst.appendChild(
    deepEl("p", "evidence-summary", screenSafe(reason)));
  panel.appendChild(verdictFirst);

  const steps = deepEl("ol", "combined-steps");
  (combined.steps || []).forEach((step) => {
    const item = deepEl("li", `is-${screenSafe(step.status)}`);
    item.append(deepEl("strong", "", screenSafe(step.label)),
                deepEl("span", "", ` — ${screenSafe(step.status)}: ${screenSafe(step.detail)}`));
    steps.appendChild(item);
  });
  panel.appendChild(steps);
  const combinedNav = deepEl("nav", "result-nav combined-nav");
  combinedNav.setAttribute("aria-label", "Combined result sections");
  [["#collection-log-panel", "Where data was collected"],
   ["#deep-final-answer", "One final answer"]].forEach(
    ([href, label]) => {
      const link = deepEl("a", "", label);
      link.href = href;
      combinedNav.appendChild(link);
    });
  panel.appendChild(combinedNav);

  const grid = deepEl("div", "combined-grid");
  grid.appendChild(combinedCard("1. TF-IDF ML model", ml.status || "completed", [
    `${ml.verdict || "ML result"} · ${ml.confidence_percent ?? ""}% pattern score`,
    `Real ${ml.real_percent ?? "—"}% · Fake ${ml.fake_percent ?? "—"}% · ${ml.language || "English"}`,
    ml.note || "Writing-pattern opinion only — not evidence.",
  ]));
  grid.appendChild(combinedCard("2. Transformer second opinion", trans.status || "unavailable", [
    trans.available
      ? `${trans.leaning || trans.verdict || "Ready"} · ${trans.confidence_percent ?? ""}% pattern score`
      : (trans.message || trans.state || "Not available on this server"),
    trans.note || "Second pattern opinion only — not evidence.",
  ]));
  grid.appendChild(combinedCard("3. Live evidence + claims", evidence.status || "unavailable", [
    evidence.headline || "Evidence check unavailable",
    `Official ${evidence.official_count ?? 0} · Fact-checks ${evidence.fact_check_count ?? 0} · Trusted news ${evidence.trusted_news_count ?? 0}`,
    `Claims: ${claims.status || "UNVERIFIED"} (${claims.checked_count ?? 0} checked)`,
    evidence.note || "Missing evidence stays UNVERIFIED, never fake.",
  ]));
  grid.appendChild(combinedCard("4. CrewAI 12 agents", crewai.status || "blocked", [
    crewai.provider_label
      ? `Completed by ${crewai.provider_label}${crewai.provider_model ? ` (${crewai.provider_model})` : ""}${crewai.fallback_used ? " after fallback" : ""}`
      : (crewai.message || data.error || "CrewAI did not run"),
    `${crewai.agent_count || 12} agents · Gemini first, Groq fallback`,
    "Includes Knowledge Sources Agent: Wikipedia · IMF · Pakpedia · Urdu Wikipedia · HEC National Digital Library · UrduPoint · ELIB.PK",
    ...(crewai.setup || []),
  ]));
  panel.appendChild(grid);
  panel.appendChild(renderCollectionLog(
    combined.collection_log || data.collection_log ||
    (data.final_answer || {}).collection_log));
  output.appendChild(panel);
  watchStickyVerdict(verdictFirst, {
    word: display.word, kind: display.kind,
    real_percent: display.real_percent ?? ml.real_percent,
    fake_percent: display.fake_percent ?? ml.fake_percent,
  });

  renderDeepFinalAnswer(output, data, true);
}

function renderDeepFinalAnswer(output, data, combinedMode = false) {
  const answer = data.final_answer || (data.combined || {}).final_answer || {};
  const card = deepEl("article", "deep-final");
  card.id = "deep-final-answer";
  card.setAttribute("aria-label", "ML and CrewAI together final answer");

  const head = deepEl("div", "deep-final-head");
  head.append(
    deepEl("p", "deep-final-kicker", "5. One final answer — ML + evidence + CrewAI together"),
    deepEl("h5", "deep-final-verdict",
           screenSafe(answer.verdict || data.status) || "UNVERIFIED"),
    deepEl("h6", "deep-final-subtitle", "Why"),
    deepEl("p", "deep-final-reason",
           screenSafe(answer.reason || data.explanation)),
  );
  card.appendChild(head);
  const providerLabel = answer.provider_label || data.provider_label;
  if (providerLabel && !combinedMode) {
    card.appendChild(deepEl(
      "p", "deep-final-note",
      `Completed by ${screenSafe(providerLabel)}` +
      ((answer.provider_model || data.model)
        ? ` (${screenSafe(answer.provider_model || data.model)})` : "") +
      ((answer.fallback_used || data.fallback_used)
        ? ". The first provider did not complete, so this provider reran the crew."
        : ".")));
  }

  const claims = answer.claims_table || [];
  if (claims.length) {
    card.appendChild(deepEl("h6", "deep-final-subtitle", "Claim check"));
    const tableWrap = deepEl("div", "deep-table-wrap");
    const table = deepEl("table", "deep-claims-table");
    const thead = deepEl("thead");
    const headRow = deepEl("tr");
    ["Claim", "Status", "Why"].forEach((label) =>
      headRow.appendChild(deepEl("th", "", label)));
    thead.appendChild(headRow);
    const tbody = deepEl("tbody");
    claims.forEach((claim) => {
      const row = deepEl("tr");
      const claimCell = deepEl("td", "deep-claim-text");
      claimCell.dir = "auto";
      claimCell.textContent = screenSafe(claim.claim);
      const bits = (claim.entities_dates_numbers || []).map(screenSafe).filter(Boolean);
      if (bits.length) claimCell.appendChild(deepEl(
        "span", "deep-claim-meta", `Checked: ${bits.join(" · ")}`));
      const whyCell = deepEl("td", "", screenSafe(claim.reason));
      [["Supporting", claim.supporting_sources],
       ["Contradicting", claim.contradicting_sources]].forEach(
        ([label, items]) => {
          (items || []).forEach((item) => {
            const line = deepEl("span", "deep-claim-source");
            line.append(`${label}: `);
            const link = deepEl("a", "",
              screenSafe(item.title) || screenSafe(item.publisher) || item.url);
            link.href = item.url; link.target = "_blank";
            link.rel = "noopener noreferrer";
            line.append(link, document.createTextNode(
              [screenSafe(item.publisher), screenSafe(item.domain),
               item.published ? String(item.published).slice(0, 25) : "",
               item.syndicated_copies
                 ? `copied on ${item.syndicated_copies} other website(s), counted once` : ""]
                .filter(Boolean).join(" · ")));
            whyCell.appendChild(line);
          });
        });
      row.append(claimCell,
        deepEl("td", "deep-claim-status", screenSafe(claim.status)),
        whyCell);
      tbody.appendChild(row);
    });
    table.append(thead, tbody); tableWrap.appendChild(table); card.appendChild(tableWrap);
  }

  const groups = answer.sources_used || {};
  const hasSources = DEEP_SOURCE_GROUPS.some(([key]) => (groups[key] || []).length);
  card.appendChild(deepEl("h6", "deep-final-subtitle", "Sources used"));
  if (!hasSources) {
    card.appendChild(deepEl("p", "deep-final-note",
      combinedMode
        ? "No source links are repeated here. Evidence counts are in step 3 above; missing evidence stays UNVERIFIED and is never treated as fake."
        : "No matching official, trusted-news or fact-check report was retrieved, so the answer stays UNVERIFIED."));
  }
  DEEP_SOURCE_GROUPS.forEach(([key, label]) => {
    const items = groups[key] || [];
    if (!items.length) return;
    card.appendChild(deepEl("p", "evidence-group-label", label));
    const list = deepEl("ul", "evidence-list");
    items.forEach((item) => {
      const li = deepEl("li", `evidence-item is-${key === "fact_checkers" ? "factcheck" : key}`);
      const link = deepEl("a", "", screenSafe(item.title) || item.url);
      link.href = item.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      const meta = deepEl("p", "evidence-meta", [
        DEEP_SOURCE_TYPE_LABELS[item.source_type] || "",
        screenSafe(item.publisher), screenSafe(item.domain),
        item.syndicated_copies ? `same report copied on ${item.syndicated_copies} other website(s), counted once` : "",
        item.published ? String(item.published).slice(0, 25) : "",
      ].filter(Boolean).join(" · "));
      li.append(link, meta); list.appendChild(li);
    });
    card.appendChild(list);
  });

  {
    const background = answer.background_information ||
      (data.combined || {}).knowledge_sources || {};
    card.appendChild(deepEl("h6", "deep-final-subtitle",
                            "Background information"));
    card.appendChild(deepEl("p", "deep-final-note",
      screenSafe(background.message) ||
      "Knowledge Sources Agent background was unavailable."));
    const bgItems = background.items || [];
    if (bgItems.length) {
      const list = deepEl("ul", "evidence-list background-list");
      bgItems.forEach((item) => {
        const li = deepEl("li", "evidence-item background-item");
        const link = deepEl("a", "",
          screenSafe(item.title) || item.url);
        link.href = item.url; link.target = "_blank";
        link.rel = "noopener noreferrer";
        const meta = deepEl("p", "evidence-meta", [
          screenSafe(item.source || item.publisher),
          DEEP_SOURCE_TYPE_LABELS[item.source_type] ||
            screenSafe(item.source_type),
          screenSafe(item.domain),
          item.published ? String(item.published).slice(0, 25) : "",
          item.background_only ? "background only — not proof alone" : "",
        ].filter(Boolean).join(" · "));
        li.append(link, meta);
        if (item.extract) {
          const extract = deepEl("p", "background-extract",
                                 screenSafe(item.extract));
          extract.dir = "auto";
          li.appendChild(extract);
        }
        if (item.classification_note) li.appendChild(deepEl(
          "p", "deep-final-note", screenSafe(item.classification_note)));
        list.appendChild(li);
      });
      card.appendChild(list);
    }
    if (background.note) card.appendChild(deepEl(
      "p", "deep-final-note", screenSafe(background.note)));
  }

  if (!combinedMode) {
    card.appendChild(renderCollectionLog(
      answer.collection_log || data.collection_log ||
      (data.combined || {}).collection_log));
  }
  {
    const scores = answer.model_scores || {};
    const combinedMl = (data.combined || {}).ml || {};
    const combinedTrans = (data.combined || {}).transformer || {};
    const tfidf = scores.tfidf || {}; const trans = scores.transformer || {};
    const scoreBox = deepEl("div", "deep-score-line");
    scoreBox.appendChild(deepEl("p", "deep-final-subtitle", "Model pattern scores"));
    scoreBox.appendChild(deepEl("p", "", [
      `TF-IDF ${screenSafe(tfidf.leaning || combinedMl.leaning || "")} ${tfidf.confidence_percent ?? combinedMl.confidence_percent ?? ""}%`.trim(),
      (trans.available || combinedTrans.available) ? `Transformer second opinion ${screenSafe(trans.leaning || combinedTrans.leaning || "")} ${trans.confidence_percent ?? combinedTrans.confidence_percent ?? ""}%`.trim()
        : "Transformer second opinion not available on this server",
    ].join(" · ")));
    scoreBox.appendChild(deepEl("p", "deep-final-note",
      screenSafe(scores.note) ||
      "Pattern scores only — not proof. Claim statuses rest on retrieved sources."));
    card.appendChild(scoreBox);
  }
  const agents = answer.agents_worked_together || data.agents || [];
  if (agents.length && !combinedMode) {
    card.appendChild(deepEl("p", "deep-final-note",
      `Agents that worked together: ${agents.map((agent) => screenSafe(agent.name)).filter(Boolean).join(" · ")}.`));
  }
  const unknowns = answer.what_is_still_unknown || [];
  if (unknowns.length) {
    card.appendChild(deepEl("h6", "deep-final-subtitle",
                            "What is still unknown"));
    const list = deepEl("ul", "deep-unknowns");
    unknowns.forEach((item) =>
      list.appendChild(deepEl("li", "", screenSafe(item))));
    card.appendChild(list);
  }
  (answer.limitations || []).slice(0, 2).forEach((note) =>
    card.appendChild(deepEl("p", "deep-final-note", screenSafe(note))));
  output.appendChild(card);
}

async function runCombinedTogether(payload, button) {
  const box = byId("combined-box");
  const output = byId("combined-output");
  const oldLabel = button.textContent;
  setHidden(resultEmpty, true);
  setHidden(box, false);
  button.disabled = true;
  button.textContent = "ML + CrewAI working together…";
  output.replaceChildren();
  const waiting = deepEl("div", "deep-waiting");
  waiting.setAttribute("role", "status");
  const waitingText = deepEl("p", "",
    "Collecting data first (ML model, official sources, trusted websites, fact-checkers, knowledge sources), then CrewAI 12 agents check it together. Where data was collected will show here as soon as collection finishes.");
  waiting.appendChild(waitingText);
  output.appendChild(waiting);
  const runningLog = deepEl("div", "collection-running");
  output.appendChild(runningLog);
  const showRunningLog = (payload) => {
    const log = payload.collection_log ||
      (payload.progress || {}).collection_log;
    if (log && !runningLog.hasChildNodes()) {
      runningLog.appendChild(renderCollectionLog(log, true));
    }
    const stageLabel = payload.stage_label ||
      (payload.progress || {}).stage_label;
    if (stageLabel) waitingText.textContent = screenSafe(stageLabel);
  };
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });

  const showCombinedError = (data) => {
    output.replaceChildren();
    if (data.combined) { renderCombinedPanel(output, data); return; }
    const errorBox = deepEl("div", "deep-error-box");
    errorBox.appendChild(deepEl("p", "deep-error",
      screenSafe(data.error) || "ML + CrewAI together could not run."));
    (data.setup || []).forEach((step) =>
      errorBox.appendChild(deepEl("p", "evidence-note", screenSafe(step))));
    output.appendChild(errorBox);
  };

  try {
    const response = await fetch("/api/deep-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, analysis_id: lastAnalysisId, async: true }),
    });
    let data = await response.json().catch(() => ({}));
    if (response.status === 202 && data.job_id) {
      showRunningLog(data);
      const startedAt = Date.now();
      const deadline = startedAt + 6 * 60 * 1000;
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, data.poll_after_ms || 3000));
        const statusResponse = await fetch(data.status_url || `/api/deep-check/${data.job_id}`);
        const job = await statusResponse.json().catch(() => ({}));
        if (!statusResponse.ok) { showCombinedError(job); return; }
        if (job.status === "completed") {
          output.replaceChildren(); renderCombinedPanel(output, job.result || {}); return;
        }
        if (job.status === "failed") { showCombinedError(job.error || {}); return; }
        showRunningLog(job);
        const seconds = Math.round((Date.now() - startedAt) / 1000);
        const stageLabel = job.stage_label ||
          (job.progress || {}).stage_label;
        waitingText.textContent = stageLabel
          ? `${screenSafe(stageLabel)} (${seconds} seconds so far). One final answer will appear here — please keep this page open.`
          : `ML + CrewAI together is ${job.status} (${seconds} seconds so far). One final answer will appear here — please keep this page open.`;
        data = job;
      }
      showCombinedError({ error: "ML + CrewAI together is taking longer than six minutes. Wait a little, then run it once more." });
      return;
    }
    output.replaceChildren();
    if (!response.ok && !data.combined) { showCombinedError(data); return; }
    renderCombinedPanel(output, data);
  } catch {
    showCombinedError({ error: "Network error. Is the Flask server still running?" });
  } finally {
    button.disabled = false;
    button.textContent = oldLabel;
  }
}

byId("deep-button").addEventListener("click", async (event) => {
  if (!lastDeepPayload) return;
  await runCombinedTogether(lastDeepPayload, event.currentTarget);
});
byId("combined-button").addEventListener("click", async (event) => {
  const headline = headlineInput.value.trim();
  const text = articleInput.value.trim();
  showError("");
  if (headline.length + text.length < 30) {
    showError("Please paste a fuller headline or article (at least 30 characters) for ML + CrewAI together.");
    articleInput.focus(); return;
  }
  lastDeepPayload = { headline, text };
  await runCombinedTogether(lastDeepPayload, event.currentTarget);
});
byId("combined-link-button").addEventListener("click", async (event) => {
  const url = linkInput.value.trim();
  if (!url) { showLinkError("Paste a YouTube, X or news-article link first."); linkInput.focus(); return; }
  showLinkError("");
  lastDeepPayload = { url };
  await runCombinedTogether(lastDeepPayload, event.currentTarget);
});


/* ---------------- Tabs: paste text / paste link ---------------- */
const tabText = byId("tab-text");
const tabLink = byId("tab-link");
const linkForm = byId("link-form");
const linkInput = byId("link-url");
const linkError = byId("link-error");
const linkSubmitButton = byId("link-submit-button");
const linkSubmitLabel = byId("link-submit-label");

function selectTab(linkMode, focusField = true) {
  tabText.classList.toggle("is-active", !linkMode);
  tabLink.classList.toggle("is-active", linkMode);
  tabText.setAttribute("aria-selected", String(!linkMode));
  tabLink.setAttribute("aria-selected", String(linkMode));
  tabText.tabIndex = linkMode ? -1 : 0;
  tabLink.tabIndex = linkMode ? 0 : -1;
  setHidden(form, linkMode);
  setHidden(linkForm, !linkMode);
  if (focusField) (linkMode ? linkInput : headlineInput).focus();
}
tabText.addEventListener("click", () => selectTab(false));
tabLink.addEventListener("click", () => selectTab(true));
[tabText, tabLink].forEach((tab) => {
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const linkMode = event.key === "ArrowRight" || event.key === "End";
    selectTab(linkMode, false);
    (linkMode ? tabLink : tabText).focus();
  });
});

function showLinkError(message) {
  linkError.textContent = message;
  setHidden(linkError, !message);
  linkInput.setAttribute("aria-invalid", String(Boolean(message)));
}

linkForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = linkInput.value.trim();
  showLinkError("");
  if (!url) {
    showLinkError("Paste a YouTube, X or news-article link first.");
    linkInput.focus();
    return;
  }
  linkSubmitButton.disabled = true;
  linkSubmitLabel.textContent = "Opening link, checking + searching evidence…";
  try {
    const response = await fetch("/api/predict-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || "The server could not check that link. Please try again.");
    }
    lastHeadline = data.source ? screenSafe(data.source.title) : "";
    lastDeepPayload = { url };
    renderResult(data);
    saveToHistory(data, lastHeadline, url);
  } catch (error) {
    showLinkError(error.message || "Network error. Is the Flask server still running?");
  } finally {
    linkSubmitButton.disabled = false;
    linkSubmitLabel.textContent = "Fetch & Check Link";
  }
});

/* ---------------- MongoDB storage status / saved history / feedback ----------------
   All optional: with no MongoDB on the server these stay hidden and
   the browser-only history above keeps working as before. */
let lastAnalysisId = null;

async function loadStorageStatus() {
  const note = byId("storage-status");
  try {
    const response = await fetch("/api/health");
    const data = await response.json().catch(() => ({}));
    const storage = data.storage || {};
    if (storage.connected && storage.history_readable === false) {
      note.textContent = "Saved checks are on, and saved history is private on this server.";
    } else if (storage.connected) {
      note.textContent = "Saved checks are on: result metadata and evidence links are stored in MongoDB.";
      loadServerHistory();
    } else if (storage.configured) {
      note.textContent = "MongoDB is configured but not reachable right now, so checks are not being saved.";
    } else {
      note.textContent = "Server saving is off (no MongoDB configured).";
    }
  } catch {
    note.textContent = "";
  }
}

async function loadServerHistory() {
  const section = byId("server-history-section");
  const list = byId("server-history-list");
  try {
    const response = await fetch("/api/history?page=1&page_size=6");
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      setHidden(section, true);
      return;
    }
    const items = data.items || [];
    setHidden(section, items.length === 0);
    list.replaceChildren();
    items.forEach((entry) => {
      const item = document.createElement("li");
      item.className = "history-item";
      const title = document.createElement("span");
      title.className = "history-title";
      title.textContent = screenSafe(entry.headline || entry.extracted_title) || "Saved check";
      const meta = document.createElement("span");
      meta.className = "history-meta";
      meta.textContent = [entry.detected_language, entry.input_type,
        entry.created_at ? new Date(entry.created_at).toLocaleString() : ""]
        .filter(Boolean).join(" · ");
      item.append(title, meta);
      list.appendChild(item);
    });
  } catch {
    setHidden(section, true);
  }
}

function updateFeedbackBox(result) {
  lastAnalysisId = (result && result.analysis_id) || null;
  const box = byId("feedback-box");
  setHidden(box, !lastAnalysisId);
  byId("feedback-note").textContent = "";
  if (lastAnalysisId) loadServerHistory();
}

document.querySelectorAll("[data-feedback]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (!lastAnalysisId) return;
    const note = byId("feedback-note");
    button.disabled = true;
    try {
      const response = await fetch(
        `/api/analysis/${lastAnalysisId}/feedback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ corrected_status: button.dataset.feedback }),
        });
      const data = await response.json().catch(() => ({}));
      note.textContent = response.ok
        ? "Thanks — your correction was saved."
        : (screenSafe(data.error) || "Could not save feedback.");
    } catch {
      note.textContent = "Network error. Is the Flask server still running?";
    } finally {
      button.disabled = false;
    }
  });
});

loadStorageStatus();
