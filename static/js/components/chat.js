/* Chatbot interaction bar (floating dock). */

(function () {
  const root = document.getElementById("chat-root");
  root.innerHTML = `
    <button class="chat-fab" id="chat-fab" aria-label="Chat">💬</button>
    <div class="chat-panel hidden" id="chat-panel">
      <div class="chat-head"><span>AniRec assistant</span><button id="chat-close" aria-label="Close">×</button></div>
      <div class="chat-msgs" id="chat-msgs"></div>
      <form class="chat-input" id="chat-form">
        <input id="chat-text" placeholder="Ask for recommendations…" autocomplete="off">
        <button type="submit">Send</button>
      </form>
    </div>`;

  const fab = document.getElementById("chat-fab");
  const panel = document.getElementById("chat-panel");
  const msgs = document.getElementById("chat-msgs");
  const form = document.getElementById("chat-form");
  const text = document.getElementById("chat-text");
  const history = [];

  fab.addEventListener("click", () => {
    panel.classList.toggle("hidden");
    if (!panel.classList.contains("hidden")) text.focus();
  });
  document.getElementById("chat-close").addEventListener("click", () => panel.classList.add("hidden"));

  function addMsg(role, html) {
    const el = document.createElement("div");
    el.className = `msg ${role}`;
    el.innerHTML = html;
    msgs.appendChild(el);
    msgs.scrollTop = msgs.scrollHeight;
    return el;
  }

  function renderReply(textContent) {
    // **title** -> clickable chip that navigates to the top search result
    return App.esc(textContent)
      .replace(/\*\*(.+?)\*\*/g, (_, title) =>
        `<span class="anime-chip" data-title="${App.esc(title)}">${App.esc(title)}</span>`);
  }

  msgs.addEventListener("click", async (e) => {
    const chip = e.target.closest(".anime-chip");
    if (!chip) return;
    chip.style.opacity = ".6";
    try {
      const data = await API.get("/api/search", { q: chip.dataset.title, limit: 1 });
      if (data.results.length) App.go(`#/anime/${data.results[0].mal_id}`);
      else App.toast("Couldn't find that anime.");
    } finally {
      chip.style.opacity = "";
    }
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = text.value.trim();
    if (!msg) return;
    text.value = "";
    addMsg("user", App.esc(msg));
    history.push({ role: "user", content: msg });

    const typing = addMsg("bot", `<span class="chat-typing">typing…</span>`);
    try {
      const data = await API.post("/api/chat", { message: msg, history: history.slice(-12).slice(0, -1) });
      typing.remove();
      addMsg("bot", renderReply(data.reply));
      history.push({ role: "assistant", content: data.reply });
    } catch (err) {
      typing.remove();
      addMsg("bot", App.esc("Sorry, something went wrong: " + err.message));
    }
  });

  window.Chat = { open: () => { panel.classList.remove("hidden"); } };
})();
