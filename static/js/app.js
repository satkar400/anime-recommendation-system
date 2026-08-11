/* Tiny hash router: #/  #/survey  #/anime/123  #/search?q=... */

window.App = window.App || {};

function parseRoute() {
  const raw = location.hash.replace(/^#\/?/, ""); // "anime/16498" | "search?q=x"
  const [pathPart, queryPart] = raw.split("?");
  const segs = pathPart.split("/").filter(Boolean);
  const params = new URLSearchParams(queryPart || "");
  return { segs, params };
}

async function render() {
  const { segs, params } = parseRoute();
  const view = document.getElementById("view");

  // highlight active nav
  document.querySelectorAll(".nav a").forEach((a) => {
    a.classList.toggle("active", segs[0] === (a.dataset.nav || ""));
  });

  try {
    if (segs[0] === "survey") await Views.survey(params);
    else if (segs[0] === "anime" && segs[1]) { params.set("id", segs[1]); await Views.anime(params); }
    else if (segs[0] === "search") await Views.home(params);
    else await Views.home(params);
  } catch (err) {
    view.innerHTML = `<div class="empty">Something went wrong: ${App.esc(err.message)}</div>`;
  }
}

window.addEventListener("hashchange", render);
render();
