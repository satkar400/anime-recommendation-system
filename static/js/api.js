/* Shared API + helpers. */

const API_BASE = (window.APP_API || "").replace(/\/+$/, "");

const API = {
  async get(path, params) {
    const url = new URL(API_BASE + path, location.origin);
    for (const [k, v] of Object.entries(params || {})) {
      if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, v);
    }
    const res = await fetch(url);
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  },
  async post(path, body) {
    const res = await fetch(API_BASE + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  },
};

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function hue(id) {
  let h = 0;
  for (const ch of String(id)) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return h;
}

function initials(title) {
  return String(title).split(/\s+/).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
}

function cardHTML(a) {
  const h = hue(a.mal_id);
  return `
  <div class="card" data-id="${a.mal_id}" tabindex="0">
    <div class="poster" style="--h:${h}">
      <span>${esc(initials(a.title))}</span>
      ${a.image_url ? `<img src="${esc(a.image_url)}" alt="" loading="lazy" onerror="this.remove()">` : ""}
    </div>
    <div class="card-body">
      <h3>${esc(a.title)}</h3>
      <p class="meta">Popularity #${esc(a.popularity)}</p>
      ${a.reason ? `<p class="reason">Because you liked ${esc(a.reason)}</p>` : ""}
    </div>
  </div>`;
}

function bindCards(container) {
  container.querySelectorAll(".card").forEach((el) => {
    const id = el.dataset.id;
    el.addEventListener("click", () => {
      API.post("/api/events", { type: "anime_click", mal_id: Number(id) }).catch(() => {});
      App.go(`#/anime/${id}`);
    });
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") el.click();
    });
  });
}

function sendImpression(ids) {
  for (const id of ids) {
    API.post("/api/events", { type: "recommendation_impression", mal_id: Number(id) }).catch(() => {});
  }
}

window.App = window.App || {};
Object.assign(App, {
  esc,
  hue,
  cardHTML,
  bindCards,
  sendImpression,
  toast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(this._toastT);
    this._toastT = setTimeout(() => t.classList.add("hidden"), 2600);
  },
  go(hash) {
    location.hash = hash;
  },
});
