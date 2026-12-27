/**
 * AniRec frontend
 * - Cold-start onboarding (genres/mood/source/seed) + Skip
 * - Skip -> browser geolocation/locale region hint -> /api/home (regional popularity fallback, then random 40)
 * - Catalog grid with search/filter, anime detail + LightGBM reranked recs
 * - Per-rec model scores + explanation + batch metrics panel
 * - Session/localStorage: visited history, watched+scores, click tracking; personalized recs via /api/recommendations/session
 * - Evaluation metrics view from /api/evaluation
 * - Bottom chatbot widget (scoped to anime / models-metrics / how-to-use)
 */
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const API = '';

  // ---------- State ----------
  const state = {
    catalog: [],
    total: 0,
    offset: 0,
    limit: 40,
    currentAnime: null,
    currentRecs: null,
    selectedGenres: new Set(),
    selectedSeed: null,
    homeMode: 'default',
    sessionId: getOrCreateSessionId(),
    watched: loadJSON('anirec_watched', []),      // [{mal_id,title,image_url,score}]
    history: loadJSON('anirec_history', []),      // [{mal_id,title,image_url,genres}]
    clickedIds: loadJSON('anirec_clicks', []),
    searchHistory: loadJSON('anirec_searches', []),
    theme: null,
  };

  function getOrCreateSessionId() {
    let id = localStorage.getItem('anirec_session_id');
    if (!id) { id = 's_' + Math.random().toString(36).slice(2) + Date.now().toString(36); localStorage.setItem('anirec_session_id', id); }
    return id;
  }
  function loadJSON(key, fallback) { try { const v = JSON.parse(localStorage.getItem(key)); return v ?? fallback; } catch { return fallback; } }
  function saveJSON(key, val) { localStorage.setItem(key, JSON.stringify(val)); }
  function persistSession() {
    saveJSON('anirec_watched', state.watched);
    saveJSON('anirec_history', state.history.slice(0, 60));
    saveJSON('anirec_clicks', state.clickedIds.slice(-200));
    saveJSON('anirec_searches', state.searchHistory.slice(-100));
  }

  function getExcludedIds() {
    // Rated/watched anime should not be suggested again.
    return new Set((state.watched || []).map(w => Number(w.mal_id)).filter(Number.isFinite));
  }

  function scrollToResults() {
    const target = document.getElementById('gridEyebrow') || document.getElementById('homeGrid');
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function scrollToDetailRecs() {
    const target = document.querySelector('#detailContent .section-head') || document.getElementById('recGrid');
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function setSessionStatus(msg, isError=false) {
    const el = $('#sessionDataStatus');
    if (!el) return;
    el.textContent = msg || '';
    el.style.color = isError ? 'var(--accent)' : '';
  }

  // ---------- Theme ----------
  function initTheme() {
    const saved = localStorage.getItem('anirec_theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    const theme = saved || (prefersDark ? 'dark' : 'dark'); // default dark, respect saved; system dark -> dark, system light -> light
    applyTheme(saved ? saved : (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
  }
  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute('data-theme', theme);
    $('#themeIcon').textContent = theme === 'dark' ? '☾' : '☀';
    $('#themeLabel').textContent = theme === 'dark' ? 'Dark' : 'Light';
    localStorage.setItem('anirec_theme', theme);
  }
  function toggleTheme() { applyTheme(state.theme === 'dark' ? 'light' : 'dark'); }

  // ---------- API ----------
  async function api(path, opts = {}) {
    const res = await fetch(API + path, { headers: { 'Content-Type': 'application/json' }, ...opts });
    if (!res.ok) {
      let msg = 'Request failed';
      try { const e = await res.json(); msg = e.detail || JSON.stringify(e); } catch {}
      throw new Error(msg);
    }
    return res.json();
  }

  // ---------- Navigation ----------
  function showView(id) {
    $$('.view').forEach(v => v.classList.toggle('active', v.id === id));
    $$('.nav-btn[data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === id));
    window.scrollTo({ top: 0, behavior: 'smooth' });
    if (id === 'evalView') loadEvaluation();
    if (id === 'historyView') renderHistoryView();
  }

  // ---------- Utils ----------
  function esc(s) { return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
  function trunc(s, n) { s = String(s || ''); return s.length > n ? s.slice(0, n - 1) + '…' : s; }
  function fmt(n, d=4) { if (n === null || n === undefined || Number.isNaN(Number(n))) return '—'; return Number(n).toFixed(d); }
  function fmtScore(n) { if (n === null || n === undefined || Number.isNaN(Number(n))) return '—'; return Number(n).toFixed(3); }
  function poster(url, title) {
    if (url) return `<img src="${esc(url)}" alt="${esc(title)}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'"><div class="card-poster-fallback" style="display:none">${esc(trunc(title,40))}</div>`;
    return `<div class="card-poster-fallback" style="display:flex">${esc(trunc(title,40))}</div>`;
  }
  function posterSmall(url, title, cls='rec-poster') {
    if (url) return `<img class="${cls}" src="${esc(url)}" alt="${esc(title)}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'"><div class="${cls}-fallback" style="display:none">${esc(trunc(title,35))}</div>`;
    return `<div class="${cls}-fallback" style="display:flex">${esc(trunc(title,35))}</div>`;
  }

  // ---------- Home / Onboarding ----------
  async function initHome() {
    renderSkeletons();
    try {
      const health = await api('/api/health');
      $('#statCatalog').textContent = health.catalog_size?.toLocaleString() || '—';
      $('#statSeeds').textContent = health.seeds_with_candidates?.toLocaleString() || '—';
    } catch (e) { /* ignore */ }

    try {
      const data = await api('/api/home?limit=40');
      setupOnboarding(data.onboarding_options || {});
      renderGrid(data.items || [], data.label || 'Popular anime', 'Discover');
      state.homeRandomFallback = data.random_fallback || [];
    } catch (e) {
      $('#homeGrid').innerHTML = `<div class="empty-state" style="grid-column:1/-1"><h2>Couldn't load catalog</h2><p class="muted">${esc(e.message)}. Make sure the API server is running.</p></div>`;
    }
  }

  function setupOnboarding(opts) {
    const genres = opts.genres || [];
    const moods = opts.moods || [];
    const sources = opts.sources || [];
    const chipWrap = $('#genreChips');
    chipWrap.innerHTML = '';
    genres.slice(0, 18).forEach(g => {
      const b = document.createElement('button');
      b.className = 'chip'; b.type = 'button'; b.textContent = g; b.dataset.genre = g;
      b.onclick = () => { b.classList.toggle('active'); if (state.selectedGenres.has(g)) state.selectedGenres.delete(g); else state.selectedGenres.add(g); };
      chipWrap.appendChild(b);
    });
    const moodSel = $('#moodSelect');
    moodSel.innerHTML = '<option value="">Any mood</option>' + moods.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
    const srcSel = $('#sourceSelect');
    srcSel.innerHTML = '<option value="">Any source</option>' + sources.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join('');
    // grid genre filter
    const gf = $('#gridGenreFilter');
    gf.innerHTML = '<option value="">All genres</option>' + genres.slice(0,30).map(g => `<option value="${esc(g)}">${esc(g)}</option>`).join('');
  }

  function resetOnboardingForm() {
    state.selectedGenres.clear();
    state.selectedSeed = null;
    $$('#genreChips .chip').forEach(ch => ch.classList.remove('active'));
    $('#moodSelect').value = '';
    $('#sourceSelect').value = '';
    $('#seedPickInput').value = '';
    $('#seedPickResults').classList.add('hidden');
    $('#seedPickResults').innerHTML = '';
    renderSelectedSeeds();
    $('#onboardingStatus').textContent = 'Form reset.';
  }

  async function submitOnboarding() {
    const genres = Array.from(state.selectedGenres).join(',');
    const mood = $('#moodSelect').value;
    const source = $('#sourceSelect').value;
    $('#onboardingStatus').textContent = 'Personalizing...';
    try {
      const params = new URLSearchParams({
        seed_genres: genres,
        seed_mood: mood,
        seed_source: source,
        session_id: state.sessionId,
        exclude: Array.from(getExcludedIds()).join(','),
        limit: '40'
      });
      const data = await api('/api/home?' + params.toString());
      const items = (data.items || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
      renderGrid(items, data.label || 'Personalized picks', 'For you');
      $('#onboardingStatus').textContent = `Showing ${items.length} picks.`;
      // if a seed anime was selected, jump to its recommendations; otherwise scroll to home results
      if (state.selectedSeed) {
        await openAnime(state.selectedSeed.mal_id);
        scrollToDetailRecs();
      } else {
        scrollToResults();
      }
    } catch (e) {
      $('#onboardingStatus').textContent = 'Could not personalize: ' + e.message;
    }
  }

  async function skipOnboarding() {
    $('#onboardingStatus').textContent = 'Finding popular anime near you...';
    let region = getRegionFromLocale();
    // try geolocation (best-effort, graceful fallback)
    try {
      const pos = await getGeolocation();
      if (pos && pos.coords) {
        region = await regionFromCoords(pos.coords.latitude, pos.coords.longitude) || region;
      }
    } catch (e) { /* permission denied or unavailable - fallback to locale */ }

    try {
      const params = new URLSearchParams({ skip: 'true', region: region || '', session_id: state.sessionId, exclude: Array.from(getExcludedIds()).join(','), limit: '40' });
      const data = await api('/api/home?' + params.toString());
      let items = (data.items || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
      let label = data.label || 'Popular anime';
      let eyebrow = region ? `Popular near ${region}` : 'Popular picks';
      if (!items.length) {
        items = (data.random_fallback || state.homeRandomFallback || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
        label = 'Random picks from the catalog';
        eyebrow = 'Fallback';
      }
      renderGrid(items, label, eyebrow);
      $('#onboardingStatus').textContent = region ? `Used region hint: ${region}.` : 'No location permission; showing global popular picks.';
      scrollToResults();
    } catch (e) {
      // final fallback: random local
      const fallback = (state.homeRandomFallback || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
      if (fallback.length) {
        renderGrid(fallback, 'Random picks from the catalog', 'Fallback');
        $('#onboardingStatus').textContent = 'Showing random fallback picks.';
        scrollToResults();
      } else {
        $('#onboardingStatus').textContent = 'Could not load fallback: ' + e.message;
      }
    }
  }

  function getRegionFromLocale() {
    try {
      const loc = Intl.DateTimeFormat().resolvedOptions().locale || navigator.language || '';
      const m = loc.match(/-([A-Z]{2})$/i);
      if (m) return m[1].toUpperCase();
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || '';
      const tzMap = { 'Asia/Tokyo':'JP','Asia/Seoul':'KR','Asia/Kolkata':'IN','Asia/Manila':'PH','Asia/Jakarta':'ID','Europe/London':'GB','Europe/Paris':'FR','Europe/Berlin':'DE','America/New_York':'US','America/Los_Angeles':'US','America/Chicago':'US','America/Toronto':'CA','America/Sao_Paulo':'BR','America/Mexico_City':'MX','Australia/Sydney':'AU' };
      return tzMap[tz] || '';
    } catch { return ''; }
  }
  function getGeolocation() {
    return new Promise((resolve, reject) => {
      if (!navigator.geolocation) return reject(new Error('no geolocation'));
      navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 5000, maximumAge: 600000 });
    });
  }
  async function regionFromCoords(lat, lon) {
    // No external reverse-geocode dependency; use rough bounding boxes for common regions.
    // This is a graceful approximation (documented in UI/API note).
    const boxes = [
      ['JP',24,46,122,154],['KR',33,39,124,131],['IN',6,36,68,98],['PH',4,21,116,127],['ID',-11,6,95,141],
      ['GB',49,61,-8,2],['FR',41,51,-5,10],['DE',47,55,5,15],['BR',-34,6,-74,-34],['MX',14,33,-118,-86],
      ['CA',41,84,-141,-52],['AU',-44,-10,112,154],['US',24,50,-125,-66]
    ];
    for (const [code,la1,la2,lo1,lo2] of boxes) { if (lat>=la1 && lat<=la2 && lon>=lo1 && lon<=lo2) return code; }
    return '';
  }

  // ---------- Grid ----------
  function renderSkeletons(count=12) {
    $('#homeGrid').innerHTML = Array.from({length: count}).map(() => `<div class="skeleton"></div>`).join('');
  }
  function renderGrid(items, label, eyebrow) {
    const filtered = (items || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
    state.catalog = filtered;
    $('#gridTitle').textContent = label || 'Anime';
    $('#gridEyebrow').textContent = eyebrow || 'Discover';
    $('#gridSubtitle').textContent = filtered.length ? 'Click an anime to see details and reranked recommendations.' : 'No results. Try different filters, reset/skip, or import different ratings.';
    const grid = $('#homeGrid');
    if (!filtered.length) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1"><div class="empty-icon">◌</div><h2>No anime found</h2><p class="muted">Try a different search/filter, or use Skip for popular picks.</p></div>`;
      $('#gridCount').textContent = '';
      return;
    }
    grid.innerHTML = filtered.map(a => animeCard(a)).join('');
    $$('.anime-card', grid).forEach(card => card.addEventListener('click', () => openAnime(Number(card.dataset.id))));
    $('#gridCount').textContent = `Showing ${filtered.length} anime`;
  }
  function animeCard(a) {
    const genres = esc(trunc(a.genres || 'Unknown genre', 42));
    const img = a.image_url ? `<img src="${esc(a.image_url)}" alt="${esc(a.title)}" loading="lazy" onerror="this.style.display='none';this.nextElementSibling.style.display='flex'"><div class="card-poster-fallback" style="display:none">${esc(trunc(a.title,42))}</div>` : `<div class="card-poster-fallback" style="display:flex">${esc(trunc(a.title,42))}</div>`;
    const pop = a.popularity ? `#${a.popularity} popularity` : '';
    return `
      <article class="anime-card" data-id="${a.mal_id}" tabindex="0">
        <div class="card-poster">
          ${img}
          ${a.source ? `<span class="card-badge">${esc(trunc(a.source,18))}</span>` : ''}
        </div>
        <div class="card-body">
          <h3 class="card-title" title="${esc(a.title)}">${esc(a.title)}</h3>
          <div class="card-genres">${genres}</div>
          <div class="card-meta">${esc(pop)}</div>
        </div>
      </article>`;
  }

  async function loadCatalog(append=false) {
    const q = $('#globalSearch').value.trim();
    const genre = $('#gridGenreFilter').value;
    const sort = $('#gridSort').value;
    const offset = append ? state.offset + state.limit : 0;
    try {
      const params = new URLSearchParams({ q, genre, sort, limit: String(state.limit), offset: String(offset) });
      const data = await api('/api/anime?' + params.toString());
      const items = (data.items || []).filter(a => !getExcludedIds().has(Number(a.mal_id)));
      if (append) {
        state.catalog = state.catalog.concat(items);
      } else {
        state.catalog = items;
        state.offset = 0;
      }
      state.offset = offset;
      state.total = data.total || 0;
      renderGrid(state.catalog, q ? `Results for "${q}"` : (genre ? `${genre} anime` : 'Browse catalog'), q ? 'Search' : 'Discover');
      const more = state.catalog.length < state.total;
      $('#loadMoreBtn').classList.toggle('hidden', !more);
    } catch (e) {
      $('#homeGrid').innerHTML = `<div class="empty-state" style="grid-column:1/-1"><h2>Search failed</h2><p class="muted">${esc(e.message)}</p></div>`;
    }
  }

  // ---------- Detail / Recommendations ----------
  async function openAnime(malId) {
    if (!malId) return;
    showView('detailView');
    $('#detailEmpty').classList.add('hidden');
    $('#detailContent').classList.remove('hidden');
    $('#recGrid').innerHTML = Array.from({length:4}).map(()=>`<div class="skeleton-card"></div>`).join('');
    $('#recMetricsPanel').innerHTML = '';
    try {
      const anime = await api(`/api/anime/${malId}`);
      state.currentAnime = anime;
      pushHistory(anime);
      renderDetail(anime);
      await loadRecommendations(malId);
    } catch (e) {
      $('#detailContent').classList.add('hidden');
      $('#detailEmpty').classList.remove('hidden');
      $('#detailEmpty').innerHTML = `<div class="empty-icon">!</div><h2>Could not load anime</h2><p class="muted">${esc(e.message)}</p><button class="btn btn-primary" data-go="homeView">Browse anime</button>`;
      $('#detailEmpty [data-go]')?.addEventListener('click', () => showView('homeView'));
    }
  }

  function renderDetail(a) {
    $('#detailTitle').textContent = a.title || 'Unknown';
    $('#detailSynopsis').textContent = a.synopsis || 'No synopsis available.';
    const img = $('#detailImage');
    const fb = $('#detailPosterFallback');
    if (a.image_url) {
      img.src = a.image_url; img.alt = a.title || ''; img.style.display = 'block'; fb.style.display = 'none';
      img.onerror = () => { img.style.display='none'; fb.style.display='flex'; fb.textContent = a.title || ''; };
    } else {
      img.style.display = 'none'; fb.style.display = 'flex'; fb.textContent = a.title || '';
    }
    const meta = [];
    if (a.genres) meta.push(`<span class="meta-pill accent">${esc(a.genres)}</span>`);
    if (a.source) meta.push(`<span class="meta-pill">${esc(a.source)}</span>`);
    if (a.popularity) meta.push(`<span class="meta-pill pink">Popularity #${esc(a.popularity)}</span>`);
    meta.push(`<span class="meta-pill">MAL ID: ${esc(a.mal_id)}</span>`);
    $('#detailMeta').innerHTML = meta.join('');
    const link = $('#detailMalLink');
    link.href = a.url || `https://myanimelist.net/anime/${a.mal_id}`;
    $('#watchedFeedback').textContent = isWatched(a.mal_id) ? `In your watched list (score: ${getWatchedScore(a.mal_id)}).` : '';
  }

  async function loadRecommendations(malId) {
    const topN = Number($('#topNSelect').value || 10);
    $('#recGrid').innerHTML = Array.from({length:3}).map(()=>`<div class="skeleton-card"></div>`).join('');
    try {
      const exclude = Array.from(getExcludedIds()).join(',');
      const data = await api(`/api/recommendations/${malId}?top_n=${topN}&session_id=${encodeURIComponent(state.sessionId)}&exclude=${encodeURIComponent(exclude)}`);
      state.currentRecs = data;
      const recs = (data.recommendations || []).filter(r => !getExcludedIds().has(Number(r.mal_id)));
      renderMetricsPanel(data.metrics, data.seed?.title || null);
      renderRecList(recs, 'seed');
      $('#recSubtitle').textContent = `Top ${recs.length} reranked picks for "${data.seed?.title || 'this anime'}" using LightGBM over embedding/ALS/metadata signals.`;
    } catch (e) {
      $('#recGrid').innerHTML = `<div class="empty-state"><h2>Could not load recommendations</h2><p class="muted">${esc(e.message)}</p></div>`;
    }
  }

  function renderMetricsPanel(metrics, seedTitle) {
    if (!metrics) { $('#recMetricsPanel').innerHTML = ''; return; }
    const m = metrics;
    const cards = [
      { label: 'Avg genre similarity', value: m.avg_genre_jaccard_vs_seed != null ? fmt(m.avg_genre_jaccard_vs_seed, 3) : (m.avg_genre_jaccard_within_list != null ? fmt(m.avg_genre_jaccard_within_list,3) : '—'), note: seedTitle ? `Jaccard vs "${trunc(seedTitle,28)}"` : 'Within recommendation list', cls: 'cyan' },
      { label: 'Avg shared genres', value: m.avg_shared_genres_vs_seed != null ? fmt(m.avg_shared_genres_vs_seed, 2) : '—', note: 'Overlap count vs seed', cls: 'pink' },
      { label: 'Avg reranker score', value: m.avg_reranker_score != null ? fmt(m.avg_reranker_score, 4) : '—', note: 'LightGBM ranking score', cls: 'amber' },
      { label: 'Score spread', value: m.score_spread != null ? fmt(m.score_spread, 4) : '—', note: 'Max-min reranker score', cls: '' },
      { label: 'List diversity', value: m.diversity_genre != null ? fmt(m.diversity_genre, 3) : '—', note: '1 - avg pairwise genre Jaccard', cls: 'violet' },
      { label: 'Novelty (popularity)', value: m.novelty_popularity_percentile != null ? fmt(m.novelty_popularity_percentile, 3) : '—', note: 'Higher = more niche/less mainstream', cls: '' },
    ];
    $('#recMetricsPanel').innerHTML = `
      <div class="metrics-grid">
        ${cards.map(c => `
          <div class="metric-card">
            <div class="metric-label">${esc(c.label)}</div>
            <div class="metric-value ${c.cls}">${esc(c.value)}</div>
            <div class="metric-note">${esc(c.note)}</div>
          </div>`).join('')}
      </div>
      <div class="metrics-explain">
        <strong>How to read this:</strong> Genre similarity uses Jaccard overlap on catalog genre tags. Diversity measures how different recommendations are from each other. Reranker score is the LightGBM model output (higher = stronger combined signal). Novelty is based on MAL popularity rank (higher value means less mainstream).
      </div>`;
  }

  function renderRecList(recs, mode) {
    const grid = $('#recGrid');
    if (!recs.length) {
      grid.innerHTML = `<div class="empty-state"><div class="empty-icon">◌</div><h2>No recommendations available</h2><p class="muted">This anime may not have precomputed candidates in the artifact set. Try another title.</p></div>`;
      return;
    }
    grid.innerHTML = recs.map((r, i) => recCard(r, i + 1, mode)).join('');
    $$('.rec-open', grid).forEach(el => el.addEventListener('click', () => openAnime(Number(el.dataset.id))));
    $$('.rec-watch', grid).forEach(el => el.addEventListener('click', (e) => {
      e.stopPropagation();
      const id = Number(el.dataset.id);
      const title = el.dataset.title;
      const img = el.dataset.img;
      addWatched({ mal_id: id, title, image_url: img }, 8);
      el.textContent = '✓ Added';
      el.disabled = true;
    }));
  }

  function recCard(r, rank, mode) {
    const ms = r.model_scores || {};
    const scorePills = [
      pill('Reranker', ms.reranker_score, 'rerank'),
      pill('ALS', ms.als_score),
      pill('Embedding', ms.embedding_score),
      pill('Metadata', ms.metadata_encoding_score),
      pill('Weighted', ms.weighted_score),
      pill('Genre Jaccard', ms.genre_jaccard),
    ].filter(Boolean).join('');
    const personal = ms.personalized_score != null ? `<span class="score-pill"><span>Personalized</span><strong>${fmt(ms.personalized_score,4)}</strong></span>` : '';
    const support = ms.support_count ? `<span class="score-pill"><span>Support</span><strong>${ms.support_count}</strong></span>` : '';
    const img = posterSmall(r.image_url, r.title, 'rec-poster');
    const why = esc(r.explanation || 'Recommended by the reranker based on combined model signals.');
    return `
      <article class="rec-card">
        <div class="rec-open" data-id="${r.mal_id}" role="button" tabindex="0">${img}</div>
        <div class="rec-body">
          <div class="rec-top">
            <div>
              <div class="rec-rank">#${rank} Recommendation</div>
              <h3 class="rec-title rec-open" data-id="${r.mal_id}">${esc(r.title)}</h3>
              <div class="rec-genres">${esc(r.genres || '')}${r.source ? ` · ${esc(r.source)}` : ''}</div>
            </div>
            <a class="btn btn-ghost btn-sm" href="${esc(r.url || '#')}" target="_blank" rel="noopener">MAL ↗</a>
          </div>
          <div class="rec-scores">${scorePills}${personal}${support}</div>
          <div class="rec-why"><strong>Why this?</strong> ${why}</div>
          <div class="rec-actions">
            <button class="btn btn-primary btn-sm rec-open" data-id="${r.mal_id}">Open details</button>
            <button class="btn btn-ghost btn-sm rec-watch" data-id="${r.mal_id}" data-title="${esc(r.title)}" data-img="${esc(r.image_url||'')}">+ Watched</button>
          </div>
        </div>
      </article>`;
  }
  function pill(label, value, cls='') {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return '';
    return `<span class="score-pill ${cls}"><span>${esc(label)}</span><strong>${fmtScore(value)}</strong></span>`;
  }

  // ---------- Watched / History / Session ----------
  function isWatched(malId) { return state.watched.some(w => Number(w.mal_id) === Number(malId)); }
  function getWatchedScore(malId) { const w = state.watched.find(x => Number(x.mal_id) === Number(malId)); return w ? w.score : null; }
  function addWatched(anime, score) {
    const entry = { mal_id: Number(anime.mal_id), title: anime.title || '', image_url: anime.image_url || '', score: Number(score) };
    const idx = state.watched.findIndex(w => Number(w.mal_id) === entry.mal_id);
    if (idx >= 0) state.watched[idx] = { ...state.watched[idx], ...entry };
    else state.watched.unshift(entry);
    persistSession();
    syncSessionToBackend();
    renderHistoryView();
    // Refresh visible recommendations so rated items disappear immediately.
    if (state.currentAnime) loadRecommendations(state.currentAnime.mal_id);
    if ($('#historyView').classList.contains('active')) loadPersonalRecs();
  }
  function removeWatched(malId) {
    state.watched = state.watched.filter(w => Number(w.mal_id) !== Number(malId));
    persistSession(); syncSessionToBackend(); renderHistoryView();
    if (state.currentAnime) loadRecommendations(state.currentAnime.mal_id);
  }
  function pushHistory(anime) {
    const entry = { mal_id: Number(anime.mal_id), title: anime.title || '', image_url: anime.image_url || '', genres: anime.genres || '' };
    state.history = [entry, ...state.history.filter(h => Number(h.mal_id) !== entry.mal_id)].slice(0, 60);
    state.clickedIds = [entry.mal_id, ...state.clickedIds.filter(id => Number(id) !== entry.mal_id)].slice(0, 200);
    persistSession();
    syncSessionToBackend();
  }
  async function syncSessionToBackend() {
    try {
      await api('/api/recommendations/session', {
        method: 'POST',
        body: JSON.stringify({
          session_id: state.sessionId,
          watched: state.watched.map(w => ({ mal_id: Number(w.mal_id), score: Number(w.score), title: w.title || '' })),
          clicked_ids: state.clickedIds.slice(0, 200),
          search_history: state.searchHistory.slice(0, 100),
          top_n: 10,
          exclude_ids: Array.from(getExcludedIds())
        })
      });
      return true;
    } catch (e) {
      // Local persistence still works even if backend session is unavailable.
      console.warn('Session sync failed:', e);
      return false;
    }
  }

  function renderHistoryView() {
    // watched
    const wl = $('#watchedList');
    if (!state.watched.length) {
      wl.innerHTML = `<div class="empty-mini">No watched anime yet. Open an anime and click "Mark watched" with a score.</div>`;
    } else {
      wl.innerHTML = state.watched.map(w => `
        <div class="watched-item">
          ${w.image_url ? `<img src="${esc(w.image_url)}" alt="${esc(w.title)}" loading="lazy">` : `<div style="width:42px;height:58px;border-radius:8px;background:#22283a;flex-shrink:0"></div>`}
          <div style="min-width:0;flex:1">
            <div class="wi-title" data-id="${w.mal_id}">${esc(w.title)}</div>
            <div class="wi-meta">MAL ID ${w.mal_id} · rated ${w.score}/10</div>
          </div>
          <div class="wi-score">${esc(w.score)}</div>
          <button class="wi-remove" data-remove="${w.mal_id}" title="Remove">✕</button>
        </div>`).join('');
      $$('.wi-title', wl).forEach(el => el.addEventListener('click', () => openAnime(Number(el.dataset.id))));
      $$('[data-remove]', wl).forEach(el => el.addEventListener('click', () => removeWatched(Number(el.dataset.remove))));
    }
    // history
    const hl = $('#historyList');
    if (!state.history.length) {
      hl.innerHTML = `<div class="empty-mini">No viewing history yet. Click any anime to start.</div>`;
    } else {
      hl.innerHTML = state.history.slice(0, 20).map(h => `
        <div class="history-item">
          ${h.image_url ? `<img src="${esc(h.image_url)}" alt="${esc(h.title)}" loading="lazy">` : `<div style="width:42px;height:58px;border-radius:8px;background:#22283a;flex-shrink:0"></div>`}
          <div style="min-width:0;flex:1">
            <div class="wi-title" data-id="${h.mal_id}">${esc(h.title)}</div>
            <div class="wi-meta">${esc(trunc(h.genres || '', 50))}</div>
          </div>
        </div>`).join('');
      $$('.wi-title', hl).forEach(el => el.addEventListener('click', () => openAnime(Number(el.dataset.id))));
    }
  }

  async function loadPersonalRecs() {
    const grid = $('#personalRecGrid');
    const panel = $('#personalMetrics');
    if (!state.watched.length) {
      grid.innerHTML = `<div class="empty-state"><div class="empty-icon">◎</div><h2>No watched ratings yet</h2><p class="muted">Rate a few anime you've watched and I'll recompute personalized recommendations.</p></div>`;
      panel.innerHTML = '';
      return;
    }
    grid.innerHTML = Array.from({length:3}).map(()=>`<div class="skeleton-card"></div>`).join('');
    try {
      const data = await api('/api/recommendations/session', {
        method: 'POST',
        body: JSON.stringify({
          session_id: state.sessionId,
          watched: state.watched.map(w => ({ mal_id: Number(w.mal_id), score: Number(w.score), title: w.title || '' })),
          clicked_ids: state.clickedIds.slice(0, 200),
          search_history: state.searchHistory.slice(0, 100),
          top_n: 10,
          exclude_ids: Array.from(getExcludedIds())
        })
      });
      renderPersonalMetrics(data.metrics, data.watched || []);
      const recs = (data.recommendations || []).filter(r => !getExcludedIds().has(Number(r.mal_id)));
      renderPersonalRecList(recs);
      $('#personalRecSubtitle').textContent = `Based on ${state.watched.length} watched/rated title(s). Rated titles are excluded from suggestions.`;
    } catch (e) {
      grid.innerHTML = `<div class="empty-state"><h2>Could not load personalized recs</h2><p class="muted">${esc(e.message)}</p></div>`;
    }
  }

  function renderPersonalMetrics(metrics, watched) {
    const panel = $('#personalMetrics');
    if (!metrics || !metrics.count) { panel.innerHTML = ''; return; }
    const m = metrics;
    panel.innerHTML = `
      <div class="metrics-grid">
        <div class="metric-card"><div class="metric-label">Watched seeds</div><div class="metric-value pink">${watched.length}</div><div class="metric-note">Used as preference signals</div></div>
        <div class="metric-card"><div class="metric-label">Avg genre similarity</div><div class="metric-value cyan">${m.avg_genre_jaccard_vs_seed != null ? fmt(m.avg_genre_jaccard_vs_seed,3) : '—'}</div><div class="metric-note">Within recommendation list</div></div>
        <div class="metric-card"><div class="metric-label">Avg reranker score</div><div class="metric-value amber">${m.avg_reranker_score != null ? fmt(m.avg_reranker_score,4) : '—'}</div><div class="metric-note">LightGBM score</div></div>
        <div class="metric-card"><div class="metric-label">Diversity</div><div class="metric-value violet">${m.diversity_genre != null ? fmt(m.diversity_genre,3) : '—'}</div><div class="metric-note">1 - avg pairwise Jaccard</div></div>
      </div>`;
  }
  function renderPersonalRecList(recs) {
    const grid = $('#personalRecGrid');
    if (!recs.length) { grid.innerHTML = `<div class="empty-mini">No personalized recommendations yet. Rated titles are excluded automatically.</div>`; return; }
    // reuse rec card renderer but target this grid
    grid.innerHTML = recs.map((r, i) => recCard(r, i + 1, 'personal')).join('');
    $$('.rec-open', grid).forEach(el => el.addEventListener('click', () => openAnime(Number(el.dataset.id))));
    $$('.rec-watch', grid).forEach(el => el.addEventListener('click', (e) => {
      e.stopPropagation();
      addWatched({ mal_id: Number(el.dataset.id), title: el.dataset.title, image_url: el.dataset.img }, 8);
      el.textContent = '✓ Added'; el.disabled = true;
    }));
  }

  // ---------- Export / Import ratings ----------
  function exportRatings() {
    const payload = {
      schema: 'anirec.ratings.v1',
      exported_at: new Date().toISOString(),
      session_id: state.sessionId,
      watched: state.watched.map(w => ({ mal_id: Number(w.mal_id), score: Number(w.score), title: w.title || '', image_url: w.image_url || '' })),
      history: state.history.slice(0, 100),
      clicked_ids: state.clickedIds.slice(0, 200),
      search_history: state.searchHistory.slice(0, 100)
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const date = new Date().toISOString().slice(0, 10);
    a.href = url;
    a.download = `anirec-ratings-${date}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setSessionStatus(`Exported ${payload.watched.length} rating(s).`);
  }

  function normalizeImportedWatched(rawItems) {
    const valid = [];
    let invalid = 0;
    for (const item of (rawItems || [])) {
      const malId = Number(item?.mal_id ?? item?.id ?? item?.anime_id);
      const score = Number(item?.score ?? item?.rating);
      if (!Number.isFinite(malId) || malId <= 0 || !Number.isFinite(score)) {
        invalid += 1;
        continue;
      }
      valid.push({
        mal_id: Math.trunc(malId),
        score: Math.max(1, Math.min(10, score)),
        title: typeof item?.title === 'string' ? item.title : '',
        image_url: typeof item?.image_url === 'string' ? item.image_url : ''
      });
    }
    // Merge by mal_id, keeping last occurrence from file.
    const merged = new Map();
    for (const item of valid) merged.set(item.mal_id, item);
    return { items: Array.from(merged.values()), invalid };
  }

  async function importRatingsFromFile(file) {
    if (!file) return;
    try {
      const text = await file.text();
      let parsed;
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new Error('Invalid JSON file.');
      }

      // Accept either a full export payload or a plain ratings array.
      const rawWatched = Array.isArray(parsed) ? parsed
        : Array.isArray(parsed?.watched) ? parsed.watched
        : Array.isArray(parsed?.ratings) ? parsed.ratings
        : null;
      if (!rawWatched) throw new Error('JSON must contain a watched/ratings array.');

      const { items, invalid } = normalizeImportedWatched(rawWatched);
      if (!items.length) throw new Error('No valid ratings found. Expected objects with mal_id and score (1-10).');

      // Merge imported ratings into existing local state (imported wins).
      const byId = new Map(state.watched.map(w => [Number(w.mal_id), w]));
      for (const item of items) byId.set(Number(item.mal_id), { ...(byId.get(Number(item.mal_id)) || {}), ...item });
      state.watched = Array.from(byId.values());

      if (Array.isArray(parsed?.history)) {
        const seen = new Set(state.history.map(h => Number(h.mal_id)));
        for (const h of parsed.history) {
          const id = Number(h?.mal_id);
          if (!Number.isFinite(id) || seen.has(id)) continue;
          seen.add(id);
          state.history.push({ mal_id: id, title: h?.title || '', image_url: h?.image_url || '', genres: h?.genres || '' });
        }
        state.history = state.history.slice(0, 60);
      }

      persistSession();
      const synced = await syncSessionToBackend();
      renderHistoryView();
      await loadPersonalRecs();
      // Refresh current recs/home grid so imported watched titles are excluded.
      if (state.currentAnime) await loadRecommendations(state.currentAnime.mal_id);
      setSessionStatus(`Imported ${items.length} rating(s)${invalid ? `, skipped ${invalid} invalid` : ''}.${synced ? '' : ' (saved locally; server sync unavailable)'}`);
    } catch (e) {
      console.error('Import failed:', e);
      setSessionStatus(`Import failed: ${e.message}`, true);
    } finally {
      const input = $('#importRatingsInput');
      if (input) input.value = '';
    }
  }

  // ---------- Evaluation ----------
  let evalLoaded = false;
  async function loadEvaluation() {
    if (evalLoaded) return;
    const el = $('#evalContent');
    el.innerHTML = `<div class="skeleton-card"></div><div class="skeleton-card"></div>`;
    try {
      const data = await api('/api/evaluation');
      renderEvaluation(data);
      evalLoaded = true;
    } catch (e) {
      el.innerHTML = `<div class="empty-state"><h2>Could not load evaluation</h2><p class="muted">${esc(e.message)}</p></div>`;
    }
  }

  function renderEvaluation(data) {
    const r = data.reranker || {};
    const vm = r.validation_metrics || {};
    const fi = data.feature_importance || [];
    const base = data.baseline_model_evaluation || [];
    const defs = data.metric_definitions || {};
    const notes = data.notes || [];
    const maxGain = Math.max(...fi.map(x => x.importance_gain || 0), 1);

    const topCards = `
      <div class="eval-cards">
        <div class="metric-card"><div class="metric-label">NDCG@5 (validation)</div><div class="metric-value pink">${fmt(vm['val_ndcg@5'], 5)}</div><div class="metric-note">LightGBM LambdaRank, group-aware split</div></div>
        <div class="metric-card"><div class="metric-label">NDCG@10 (validation)</div><div class="metric-value cyan">${fmt(vm['val_ndcg@10'], 5)}</div><div class="metric-note">Higher = better ranking quality</div></div>
        <div class="metric-card"><div class="metric-label">Best iteration</div><div class="metric-value amber">${esc(vm.best_iteration ?? '—')}</div><div class="metric-note">Early stopping / selected model</div></div>
        <div class="metric-card"><div class="metric-label">Training rows</div><div class="metric-value">${Number(r.training_rows||0).toLocaleString()}</div><div class="metric-note">${Number(r.training_groups||0).toLocaleString()} seed groups</div></div>
      </div>`;

    const hparams = r.hyperparameters || {};
    const hparamRows = Object.entries(hparams).map(([k,v]) => `<tr><td>${esc(k)}</td><td class="td-num">${esc(v)}</td></tr>`).join('');

    const fiRows = fi.map(f => {
      const pct = ((f.importance_gain || 0) / maxGain) * 100;
      return `<tr>
        <td><strong>${esc(f.feature)}</strong><div class="bar-track"><div class="bar-fill ${f.feature==='embedding_score'?'cyan':''}" style="width:${pct.toFixed(1)}%"></div></div></td>
        <td class="td-num">${Number(f.importance_gain||0).toLocaleString(undefined,{maximumFractionDigits:2})}</td>
        <td class="td-num">${Number(f.importance_split||0).toLocaleString()}</td>
      </tr>`;
    }).join('');

    const baseRows = base.map(b => {
      const isBest = b.model.includes('Blended');
      return `<tr>
        <td><strong>${esc(b.model)}</strong>${isBest ? ' <span style="color:var(--accent-3);font-size:0.75rem">(best blend)</span>' : ''}</td>
        <td class="td-num">${b.queries}</td>
        <td class="td-num ${b.mean_precision_at_k>=0.15?'td-best':''}">${fmt(b.mean_precision_at_k,4)}</td>
        <td class="td-num ${b.mean_ndcg_at_k>=0.19?'td-best':''}">${fmt(b.mean_ndcg_at_k,4)}</td>
        <td class="td-num">${fmt(b.mean_mrr_at_k,4)}</td>
        <td class="td-num">${fmt(b.mean_map_at_k,4)}</td>
        <td class="td-num">${fmt(b.catalog_coverage,4)}</td>
      </tr>`;
    }).join('');

    const defItems = Object.entries(defs).map(([k,v]) => `
      <div class="def-item"><div class="def-term">${esc(k)}</div><div class="def-desc">${esc(v)}</div></div>`).join('');

    const split = r.split || {};
    const dataset = data.candidate_dataset || {};
    const scoreStats = dataset.score_stats || {};
    const scoreRows = Object.entries(scoreStats).map(([k,v]) => `<tr><td>${esc(k)}</td><td class="td-num">${fmt(v.min,4)}</td><td class="td-num">${fmt(v.mean,4)}</td><td class="td-num">${fmt(v.max,4)}</td></tr>`).join('');

    $('#evalContent').innerHTML = `
      ${topCards}

      <div class="eval-block">
        <h3>LightGBM Reranker (LambdaRank)</h3>
        <p class="muted">The production ranking model scores candidate anime per seed using combined signals, then sorts by reranker score. Trained with group-aware split (no seed leakage).</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Property</th><th>Value</th></tr></thead>
          <tbody>
            <tr><td>Model</td><td>${esc(r.model || 'LightGBM LambdaRank')}</td></tr>
            <tr><td>Target / group</td><td>${esc(r.target_col || 'label')} / ${esc(r.group_col || 'seed_anime_id')}</td></tr>
            <tr><td>Validation split</td><td>${Number(split.train_rows||0).toLocaleString()} train rows (${Number(split.train_seeds||0).toLocaleString()} seeds) · ${Number(split.val_rows||0).toLocaleString()} val rows (${Number(split.val_seeds||0).toLocaleString()} seeds)</td></tr>
            <tr><td>Full training set</td><td>${Number(r.training_rows||0).toLocaleString()} rows · ${Number(r.training_groups||0).toLocaleString()} groups</td></tr>
            <tr><td>Features</td><td>${(r.feature_cols||[]).map(esc).join(', ')}</td></tr>
          </tbody>
        </table></div>
      </div>

      <div class="eval-block">
        <h3>Feature importance (gain)</h3>
        <p class="muted">Which signals the reranker relied on most. Gain = total loss reduction contributed by splits on the feature.</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Feature</th><th>Gain</th><th>Split count</th></tr></thead>
          <tbody>${fiRows}</tbody>
        </table></div>
      </div>

      <div class="eval-block">
        <h3>Component model evaluation (offline)</h3>
        <p class="muted">Baseline candidate generators evaluated on 419 queries (per-query k = ground-truth size). The blended RRF merge combines signals; the LightGBM reranker is trained on top of these candidate features.</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Model</th><th>Queries</th><th>Precision@k</th><th>NDCG@k</th><th>MRR@k</th><th>MAP@k</th><th>Coverage</th></tr></thead>
          <tbody>${baseRows}</tbody>
        </table></div>
      </div>

      <div class="eval-block">
        <h3>Hyperparameters</h3>
        <p class="muted">Selected LightGBM configuration for the exported reranker.</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Parameter</th><th>Value</th></tr></thead>
          <tbody>${hparamRows || '<tr><td colspan="2" class="muted">No hyperparameters recorded.</td></tr>'}</tbody>
        </table></div>
      </div>

      <div class="eval-block">
        <h3>Candidate dataset / score distribution</h3>
        <p class="muted">Artifact-backed candidate pool used for reranking (${Number(dataset.total_candidate_rows||0).toLocaleString()} rows, ${Number(dataset.total_seeds||0).toLocaleString()} seeds).</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Signal</th><th>Min</th><th>Mean</th><th>Max</th></tr></thead>
          <tbody>${scoreRows}</tbody>
        </table></div>
      </div>

      <div class="eval-block">
        <h3>Metric definitions</h3>
        <p class="muted">What each metric means in this recommender context.</p>
        <div class="def-list">${defItems}</div>
      </div>

      <div class="eval-block">
        <h3>Notes</h3>
        <ul class="note-list">${notes.map(n => `<li>${esc(n)}</li>`).join('')}</ul>
      </div>`;
  }

  // ---------- Search ----------
  let searchTimer = null;
  function wireSearch() {
    const input = $('#globalSearch');
    const results = $('#searchResults');
    input.addEventListener('input', () => {
      clearTimeout(searchTimer);
      const q = input.value.trim();
      if (!q) { results.classList.add('hidden'); results.innerHTML=''; return; }
      searchTimer = setTimeout(() => doSearch(q, results), 250);
    });
    input.addEventListener('focus', () => { if (input.value.trim() && results.innerHTML) results.classList.remove('hidden'); });
    document.addEventListener('click', (e) => {
      if (!$('#globalSearch').contains(e.target) && !results.contains(e.target)) results.classList.add('hidden');
      const sp = $('#seedPickResults');
      if (!$('#seedPickInput').contains(e.target) && !sp.contains(e.target)) sp.classList.add('hidden');
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault(); results.classList.add('hidden');
        state.searchHistory.unshift(input.value.trim());
        persistSession();
        showView('homeView'); loadCatalog(false);
      }
    });
  }
  async function doSearch(q, container, onPick) {
    try {
      const data = await api(`/api/anime?q=${encodeURIComponent(q)}&limit=8`);
      const items = data.items || [];
      if (!items.length) { container.innerHTML = `<div class="search-result-item"><span class="muted small">No matches</span></div>`; container.classList.remove('hidden'); return; }
      container.innerHTML = items.map(a => `
        <div class="search-result-item" data-id="${a.mal_id}" data-title="${esc(a.title)}" data-img="${esc(a.image_url||'')}">
          ${a.image_url ? `<img src="${esc(a.image_url)}" alt="">` : `<div style="width:38px;height:52px;border-radius:6px;background:#22283a;flex-shrink:0"></div>`}
          <div style="min-width:0">
            <div class="sr-title">${esc(trunc(a.title,48))}</div>
            <div class="sr-meta">${esc(trunc(a.genres||'',48))}</div>
          </div>
        </div>`).join('');
      container.classList.remove('hidden');
      $$('.search-result-item[data-id]', container).forEach(el => el.addEventListener('click', () => {
        const id = Number(el.dataset.id);
        const title = el.dataset.title;
        const img = el.dataset.img;
        container.classList.add('hidden');
        if (onPick) onPick({ mal_id: id, title, image_url: img });
        else { $('#globalSearch').value = title; openAnime(id); }
      }));
    } catch (e) { container.classList.add('hidden'); }
  }

  function wireSeedPick() {
    const input = $('#seedPickInput');
    const results = $('#seedPickResults');
    let t = null;
    input.addEventListener('input', () => {
      clearTimeout(t);
      const q = input.value.trim();
      if (!q) { results.classList.add('hidden'); return; }
      t = setTimeout(() => doSearch(q, results, (anime) => {
        state.selectedSeed = anime;
        input.value = '';
        renderSelectedSeeds();
      }), 250);
    });
  }
  function renderSelectedSeeds() {
    const el = $('#selectedSeeds');
    if (!state.selectedSeed) { el.innerHTML = ''; return; }
    el.innerHTML = `<span class="chip active">${esc(state.selectedSeed.title)} <span class="chip-remove" id="clearSeed">×</span></span>`;
    $('#clearSeed').onclick = () => { state.selectedSeed = null; renderSelectedSeeds(); };
  }

  // ---------- Chatbot ----------
  function wireChat() {
    const toggle = $('#chatbotToggle');
    const panel = $('#chatbotPanel');
    const close = $('#chatbotClose');
    toggle.addEventListener('click', () => { panel.classList.toggle('hidden'); if (!panel.classList.contains('hidden')) $('#chatInput').focus(); });
    close.addEventListener('click', () => panel.classList.add('hidden'));

    $('#chatForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const input = $('#chatInput');
      const msg = input.value.trim();
      if (!msg) return;
      input.value = '';
      appendChat('user', msg);
      await sendChat(msg);
    });
    $$('.suggestion', $('#chatSuggestions')).forEach(btn => btn.addEventListener('click', async () => {
      const q = btn.dataset.q;
      appendChat('user', q);
      await sendChat(q);
    }));
  }

  function wireChatResize() {
    const panel = $('#chatbotPanel');
    if (!panel) return;
    const minW = 320, minH = 300;
    const getMaxW = () => Math.min(760, window.innerWidth - 24);
    const getMaxH = () => Math.min(820, window.innerHeight - 110);

    const saved = loadJSON('anirec_chat_size', null);
    if (saved && Number.isFinite(saved.width) && Number.isFinite(saved.height)) {
      panel.style.width = Math.max(minW, Math.min(saved.width, getMaxW())) + 'px';
      panel.style.height = Math.max(minH, Math.min(saved.height, getMaxH())) + 'px';
    }

    function startResize(e, mode) {
      if (window.innerWidth <= 560) return; // keep mobile layout stable
      e.preventDefault();
      const rect = panel.getBoundingClientRect();
      const startX = e.clientX;
      const startY = e.clientY;
      const startW = rect.width;
      const startH = rect.height;
      panel.classList.add('resizing');

      function onMove(ev) {
        const dx = startX - ev.clientX; // dragging left increases width
        const dy = startY - ev.clientY; // dragging up increases height
        let newW = startW;
        let newH = startH;
        if (mode === 'left' || mode === 'corner') newW = Math.max(minW, Math.min(startW + dx, getMaxW()));
        if (mode === 'top' || mode === 'corner') newH = Math.max(minH, Math.min(startH + dy, getMaxH()));
        panel.style.width = newW + 'px';
        panel.style.height = newH + 'px';
      }
      function onUp() {
        panel.classList.remove('resizing');
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        const rect2 = panel.getBoundingClientRect();
        saveJSON('anirec_chat_size', { width: Math.round(rect2.width), height: Math.round(rect2.height) });
      }
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
    }

    $('#chatResizeCorner')?.addEventListener('pointerdown', (e) => startResize(e, 'corner'));
    $('#chatResizeLeft')?.addEventListener('pointerdown', (e) => startResize(e, 'left'));
    $('#chatResizeTop')?.addEventListener('pointerdown', (e) => startResize(e, 'top'));
    window.addEventListener('resize', () => {
      const rect = panel.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      panel.style.width = Math.max(minW, Math.min(rect.width, getMaxW())) + 'px';
      panel.style.height = Math.max(minH, Math.min(rect.height, getMaxH())) + 'px';
    });
  }

  function appendChat(role, text, scope=null) {
    const box = $('#chatMessages');
    const div = document.createElement('div');
    div.className = `msg msg-${role}`;
    const scopeTag = scope ? `<div class="scope-tag ${scope==='out_of_scope'?'out':''}">${esc(scope.replace('_',' '))}</div>` : '';
    const safe = esc(text).replace(/\n\n/g,'</p><p>').replace(/\n/g,'<br>');
    div.innerHTML = `<div class="msg-bubble">${scopeTag}<p style="margin:0">${safe}</p></div>`;
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }
  function appendTyping() {
    const box = $('#chatMessages');
    const div = document.createElement('div');
    div.className = 'msg msg-bot'; div.id = 'typingMsg';
    div.innerHTML = `<div class="msg-bubble"><span class="typing">Thinking...</span></div>`;
    box.appendChild(div); box.scrollTop = box.scrollHeight;
  }
  function removeTyping() { $('#typingMsg')?.remove(); }

  async function sendChat(message) {
    appendTyping();
    try {
      const data = await api('/api/chat', { method: 'POST', body: JSON.stringify({ message, session_id: state.sessionId }) });
      removeTyping();
      appendChat('bot', data.answer || 'No answer.', data.scope || null);
    } catch (e) {
      removeTyping();
      appendChat('bot', 'Sorry, I could not reach the assistant. ' + e.message, 'error');
    }
  }

  // ---------- Wiring / Init ----------
  function wireUI() {
    $('#themeToggle').addEventListener('click', toggleTheme);
    $('#brandHome').addEventListener('click', () => showView('homeView'));
    $('#brandHome').addEventListener('keydown', (e) => { if (e.key==='Enter') showView('homeView'); });
    $$('.nav-btn[data-view]').forEach(btn => btn.addEventListener('click', () => showView(btn.dataset.view)));
    $$('[data-go]').forEach(btn => btn.addEventListener('click', () => showView(btn.dataset.go)));

    $('#skipOnboarding').addEventListener('click', skipOnboarding);
    $('#getPersonalized').addEventListener('click', submitOnboarding);
    $('#resetOnboarding').addEventListener('click', resetOnboardingForm);
    $('#gridGenreFilter').addEventListener('change', () => loadCatalog(false));
    $('#gridSort').addEventListener('change', () => loadCatalog(false));
    $('#loadMoreBtn').addEventListener('click', () => loadCatalog(true));
    $('#backToHome').addEventListener('click', () => showView('homeView'));
    $('#topNSelect').addEventListener('change', () => { if (state.currentAnime) loadRecommendations(state.currentAnime.mal_id); });

    $('#watchedScore').addEventListener('input', (e) => { $('#watchedScoreVal').textContent = e.target.value; });
    $('#markWatchedBtn').addEventListener('click', () => {
      if (!state.currentAnime) return;
      const score = Number($('#watchedScore').value || 8);
      addWatched(state.currentAnime, score);
      $('#watchedFeedback').textContent = `Saved "${state.currentAnime.title}" as watched (score ${score}/10). Personalized recs updated.`;
    });

    $('#clearSessionBtn').addEventListener('click', async () => {
      if (!confirm('Clear watched list and history for this session?')) return;
      state.watched = []; state.history = []; state.clickedIds = []; state.searchHistory = [];
      persistSession(); await syncSessionToBackend(); renderHistoryView();
      $('#personalRecGrid').innerHTML = ''; $('#personalMetrics').innerHTML = '';
      setSessionStatus('Session cleared.');
      if (state.currentAnime) loadRecommendations(state.currentAnime.mal_id);
    });
    $('#refreshPersonalBtn').addEventListener('click', loadPersonalRecs);
    $('#exportRatingsBtn').addEventListener('click', exportRatings);
    $('#importRatingsBtn').addEventListener('click', () => $('#importRatingsInput').click());
    $('#importRatingsInput').addEventListener('change', (e) => importRatingsFromFile(e.target.files?.[0]));

    wireSearch();
    wireSeedPick();
    wireChat();
    wireChatResize();
  }

  async function init() {
    initTheme();
    wireUI();
    renderHistoryView();
    await initHome();
    // if there are watched items, pre-sync so backend excludes them immediately
    if (state.watched.length) {
      await syncSessionToBackend();
      loadPersonalRecs();
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();
