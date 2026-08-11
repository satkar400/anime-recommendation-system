/* Global search bar with debounced autocomplete. */

(function () {
  const input = document.getElementById("search-input");
  const box = document.getElementById("search-results");
  let timer, active = -1, items = [];

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const q = input.value.trim();
    if (!q) { box.classList.add("hidden"); items = []; return; }
    timer = setTimeout(async () => {
      try {
        const data = await API.get("/api/search", { q, limit: 8 });
        items = data.results;
        box.innerHTML = items.map((a, i) =>
          `<div class="sr-item" data-i="${i}" data-id="${a.mal_id}">
             <span class="sr-title">${esc(a.title)}</span>
             <span class="sr-meta">#${a.popularity}</span>
           </div>`).join("") || `<div class="sr-item"><span class="sr-title">No matches</span></div>`;
        active = -1;
        box.classList.remove("hidden");
      } catch (_) {}
    }, 160);
  });

  input.addEventListener("keydown", (e) => {
    const opts = box.querySelectorAll(".sr-item");
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!opts.length) return;
      active = e.key === "ArrowDown"
        ? (active + 1) % opts.length
        : (active - 1 + opts.length) % opts.length;
      opts.forEach((o, i) => o.style.background = i === active ? "var(--bg3)" : "");
    } else if (e.key === "Enter") {
      e.preventDefault();
      const sel = active >= 0 ? opts[active] : null;
      if (sel) sel.click();
      else { box.classList.add("hidden"); App.go(`#/search?q=${encodeURIComponent(input.value.trim())}`); }
    } else if (e.key === "Escape") {
      box.classList.add("hidden");
    }
  });

  box.addEventListener("mousedown", (e) => {
    const item = e.target.closest(".sr-item");
    if (!item) return;
    e.preventDefault();
    API.post("/api/events", { type: "search", mal_id: Number(item.dataset.id) }).catch(() => {});
    App.go(`#/anime/${item.dataset.id}`);
    box.classList.add("hidden");
    input.blur();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".searchwrap")) box.classList.add("hidden");
  });
})();
