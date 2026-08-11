/* Survey view: pick watched anime + score 1-10 (or skip). */
window.Views = window.Views || {};

const SURVEY_KEY = "recsys_pending";

function loadPending() {
  try { return JSON.parse(localStorage.getItem(SURVEY_KEY)) || []; } catch (_) { return []; }
}
function savePending(items) {
  localStorage.setItem(SURVEY_KEY, JSON.stringify(items));
}

function downloadCSV(rated) {
  const lines = [["mal_id", "title", "score"].join(",")];
  for (const r of rated) {
    lines.push([r.mal_id, `"${String(r.title).replace(/"/g, '""')}"`, r.score].join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "survey.csv";
  a.click();
  URL.revokeObjectURL(url);
}

async function resolveImportTitle(title, limit = 1) {
  const data = await API.get("/api/search", { q: title, limit });
  return data.results[0] || null;
}

async function importCSV(file, rated) {
  const text = await file.text();
  const rows = text.split(/\r?\n/).filter((l) => l.trim());
  const added = [], missing = [];
  for (const row of rows) {
    const cells = row.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    if (cells.length < 2) continue;
    // support: mal_id,title,score | title,score | mal_id,score
    const score = parseFloat(cells[cells.length - 1]);
    const first = cells[0];
    const second = cells.length >= 3 ? cells[1] : null;
    const id = /^\d+$/.test(first) ? +first : null;
    const title = id !== null ? second : first;

    if (id !== null) {
      if (rated.some((r) => r.mal_id === id)) continue;
      const info = await API.get(`/api/anime/${id}`).then((d) => d.anime).catch(() => null);
      if (info) {
        rated.push({ mal_id: id, title: info.title, score: isNaN(score) ? 7 : score });
        added.push(info.title);
        continue;
      }
      missing.push(String(id));
      continue;
    }
    if (title) {
      const match = await resolveImportTitle(title);
      if (match && !rated.some((r) => r.mal_id === match.mal_id)) {
        rated.push({ mal_id: match.mal_id, title: match.title, score: isNaN(score) ? 7 : score });
        added.push(match.title);
      } else {
        missing.push(title);
      }
    }
  }
  return { added, missing };
}

Views.survey = async () => {
  const view = document.getElementById("view");
  view.innerHTML = `
    <div class="page-head"><h1>Quick survey</h1>
      <div style="display:flex;gap:8px;align-items:center">
        <button class="btn ghost" id="export-csv">Export CSV</button>
        <button class="btn ghost" id="import-csv">Import CSV</button>
        <input type="file" id="import-file" accept=".csv,text/csv" class="hidden">
        <button class="btn ghost" id="reset-survey">Reset</button>
        <a class="btn ghost" href="#/">Skip</a>
      </div></div>
    <p style="color:var(--muted);margin-bottom:18px">Search for anime you've watched and give them a score. This personalizes your recommendations instantly — or skip to browse the catalog.</p>

    <div class="searchwrap survey-search">
      <input id="survey-search" type="search" placeholder="Add an anime you've watched…" autocomplete="off">
      <div id="survey-results" class="search-results hidden"></div>
    </div>

    <div class="rated-list" id="rated-list"></div>

    <div style="display:flex;gap:10px;align-items:center">
      <button class="btn" id="save-survey" disabled>Save &amp; get recommendations</button>
      <span id="survey-hint" style="color:var(--muted);font-size:13px"></span>
    </div>`;

  // Seed from saved profile if no local pending draft exists.
  const pending = loadPending();
  let rated;
  if (pending.length) {
    rated = pending.map((r) => ({ ...r }));
  } else {
    const profile = await API.get("/api/profile").catch(() => ({ rated: [] }));
    rated = (profile.rated || []).map((r) => ({ mal_id: r.mal_id, title: r.title, score: r.score }));
  }

  const renderList = () => {
    const list = document.getElementById("rated-list");
    list.innerHTML = rated.map((r, i) => `
      <div class="rated-row">
        <span class="r-title">${esc(r.title)}</span>
        <input type="range" min="1" max="10" step="1" value="${r.score}" data-i="${i}" aria-label="score">
        <span class="r-score">${r.score}</span>
        <button class="r-del" data-i="${i}" aria-label="remove">×</button>
      </div>`).join("") || `<div class="empty" style="padding:24px">Nothing added yet.</div>`;
    document.getElementById("save-survey").disabled = rated.length === 0;
    document.getElementById("survey-hint").textContent = rated.length ? `${rated.length} anime added` : "";
    savePending(rated);
  };
  renderList();

  // Push the current survey state to the server so the landing page reflects
  // additions, removals and score edits live (debounced).
  let syncTimer;
  const syncSurvey = () => {
    clearTimeout(syncTimer);
    syncTimer = setTimeout(async () => {
      try {
        await API.post("/api/survey", { items: rated.map((r) => ({ mal_id: r.mal_id, score: r.score })) });
      } catch (_) {}
    }, 400);
  };

  const listEl = document.getElementById("rated-list");
  listEl.addEventListener("input", (e) => {
    if (e.target.matches('input[type=range]')) {
      const r = rated[+e.target.dataset.i];
      r.score = +e.target.value;
      e.target.parentElement.querySelector(".r-score").textContent = r.score;
      savePending(rated);
      syncSurvey();
    }
  });
  listEl.addEventListener("click", (e) => {
    if (e.target.matches(".r-del")) {
      rated.splice(+e.target.dataset.i, 1);
      renderList();
      syncSurvey();
    }
  });

  // autocomplete picker
  const input = document.getElementById("survey-search");
  const box = document.getElementById("survey-results");
  let t;
  input.addEventListener("input", () => {
    clearTimeout(t);
    const q = input.value.trim();
    if (!q) { box.classList.add("hidden"); box.innerHTML = ""; return; }
    t = setTimeout(async () => {
      try {
        const data = await API.get("/api/search", { q, limit: 8 });
        if (input.value.trim() !== q) return; // stale response, ignore
        const items = data.results
          .filter((a) => !rated.some((r) => r.mal_id === a.mal_id))
          .map((a) => `<div class="sr-item" data-id="${a.mal_id}" data-title="${esc(a.title)}">
              <span class="sr-title">${esc(a.title)}</span><span class="sr-meta">#${a.popularity}</span></div>`)
          .join("");
        box.innerHTML = items || `<div class="sr-item"><span class="sr-title">No matches</span></div>`;
        box.classList.remove("hidden");
      } catch (_) {}
    }, 180);
  });
  box.addEventListener("click", (e) => {
    const item = e.target.closest(".sr-item");
    if (!item || !item.dataset.id) return;
    clearTimeout(t); // cancel any pending debounced search
    rated.push({ mal_id: +item.dataset.id, title: item.dataset.title, score: 7 });
    input.value = "";
    box.classList.add("hidden");
    box.innerHTML = "";
    renderList();
    syncSurvey();
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".searchwrap")) { box.classList.add("hidden"); box.innerHTML = ""; }
  });

  document.getElementById("save-survey").addEventListener("click", async () => {
    const btn = document.getElementById("save-survey");
    btn.disabled = true; btn.textContent = "Saving…";
    try {
      const data = await API.post("/api/survey", { items: rated.map((r) => ({ mal_id: r.mal_id, score: r.score })) });
      localStorage.removeItem(SURVEY_KEY);
      if (data.rejected && data.rejected.length) {
        App.toast(`Couldn't find: ${data.rejected.join(", ")} — recommendations updated`);
      } else {
        App.toast("Survey saved — recommendations updated!");
      }
      App.go("#/");
    } catch (e) {
      App.toast(e.message);
      btn.disabled = false; btn.textContent = "Save & get recommendations";
    }
  });

  document.getElementById("export-csv").addEventListener("click", () => downloadCSV(rated));

  const fileInput = document.getElementById("import-file");
  document.getElementById("import-csv").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files[0];
    if (!file) return;
    try {
      const { added, missing } = await importCSV(file, rated);
      renderList();
      syncSurvey();
      const msg = added.length ? `Imported ${added.length} anime.` : "No new anime imported.";
      if (missing.length) App.toast(`${msg} Not found: ${missing.slice(0, 3).join(", ")}${missing.length > 3 ? "…" : ""}`);
      else App.toast(msg);
    } catch (e) {
      App.toast("Import failed: " + e.message);
    } finally {
      fileInput.value = "";
    }
  });

  const resetBtn = document.getElementById("reset-survey");
  resetBtn.addEventListener("click", async () => {
    if (!confirm("Remove your survey and recommendations history?")) return;
    try {
      await API.post("/api/reset");
      localStorage.removeItem(SURVEY_KEY);
      clearTimeout(syncTimer);
      // Reload so the previously recommended anime are cleared from the feed.
      location.hash = "#/";
      location.reload();
    } catch (e) {
      App.toast(e.message);
    }
  });
};
