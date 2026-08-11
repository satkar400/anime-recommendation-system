/* Anime landing page: info + related recommendations at the bottom. */
window.Views = window.Views || {};

Views.anime = async (params) => {
  const view = document.getElementById("view");
  const id = params.get("id");
  view.innerHTML = `<div class="empty">Loading…</div>`;

  let data;
  try {
    data = await API.get(`/api/anime/${id}`);
  } catch (e) {
    view.innerHTML = `<div class="empty">${esc(e.message)}</div>`;
    return;
  }

  const a = data.anime;
  const h = App.hue(a.mal_id);
  view.innerHTML = `
    <div class="detail">
      <div class="poster" style="--h:${h}">
        <span>${esc(initials(a.title))}</span>
        ${a.image_url ? `<img src="${esc(a.image_url)}" alt="" onerror="this.remove()">` : ""}
      </div>
      <div>
        <h1>${esc(a.title)}</h1>
        <div class="chips">${a.genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("")}</div>
        <p class="synopsis">${esc(a.synopsis)}</p>
        <div class="detail-meta">
          <span>Popularity #${a.popularity}</span>
          <a href="${esc(a.url)}" target="_blank" rel="noopener">View on MyAnimeList ↗</a>
        </div>
      </div>
    </div>
    <h2 class="section-title">Because you're watching this, try…</h2>
    <div class="grid">${data.related.map((r) => App.cardHTML(r)).join("")}</div>`;

  App.bindCards(view);
  if (data.related.length) {
    App.sendImpression(data.related.map((r) => r.mal_id));
  }
};
