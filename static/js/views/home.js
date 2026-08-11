/* Home feed + search results view. */
window.Views = window.Views || {};

Views.home = async (params) => {
  const view = document.getElementById("view");
  const q = params.get("q");
  view.innerHTML = `<div class="empty">Loading…</div>`;

  let list, heading;
  if (q) {
    const data = await API.get("/api/search", { q, limit: 24 });
    heading = `<div class="page-head"><h1>Results for “${esc(q)}”</h1></div>`;
    list = data.results.map((a) => App.cardHTML(a)).join("");
    view.innerHTML = heading + `<div class="grid">${list}</div>`;
    App.bindCards(view);
    if (!list) view.insertAdjacentHTML("beforeend", `<div class="empty">No anime found for “${esc(q)}”.</div>`);
    return;
  }

  const profile = await API.get("/api/profile");
  const data = await API.get("/api/recommendations", { limit: 20 });

  const hero = `
    <section class="hero">
      <h1>AniRec</h1>
      <p>Discover your next favorite anime. Personalized recommendations, updated in real time from your activity.</p>
    </section>`;

  const banner = profile.survey_taken
    ? `<div class="banner"><p><strong>Recommendations for you</strong> — updated live from your activity.</p>
       <div><a class="btn ghost" href="#/survey">Edit survey</a>
       <button class="btn ghost" id="reset-profile">Reset</button></div></div>`
    : `<div class="banner"><p><strong>New here?</strong> Take a 30-second survey or skip and browse popular anime.</p>
       <div><a class="btn" href="#/survey">Take survey</a>
       <a class="btn ghost" href="#/">Skip</a></div></div>`;

  view.innerHTML = hero + banner + `<div class="page-head"><h1>For you</h1></div>
    <div class="grid">${data.recommendations.map((a) => App.cardHTML(a)).join("")}</div>`;

  const resetBtn = document.getElementById("reset-profile");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      if (!confirm("Remove your survey and recommendations history?")) return;
      try {
        await API.post("/api/reset");
        localStorage.removeItem("recsys_pending");
        // Reload so the previously recommended anime are cleared from the feed.
        location.reload();
      } catch (e) {
        App.toast(e.message);
      }
    });
  }

  App.bindCards(view);
  App.sendImpression(data.recommendations.map((a) => a.mal_id));
};
