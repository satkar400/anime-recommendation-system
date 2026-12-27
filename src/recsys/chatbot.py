"""Scoped chatbot routing for anime, model/metrics, and site-help questions."""

from __future__ import annotations

import logging
import re
from typing import Any

from .loader import Artifacts
from .recommender import recommend_for_seed

logger = logging.getLogger(__name__)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _contains_any(text: str, words: list[str]) -> bool:
    return any(w in text for w in words)


def detect_scope(message: str) -> str:
    """Classify a message into supported scopes."""
    t = _norm(message)
    model_words = ["model", "models", "reranker", "lightgbm", "als", "embedding", "bge", "faiss", "ndcg", "precision", "mrr", "map@", "metric", "metrics", "evaluation", "feature importance", "ranking", "rerank", "score distribution", "candidate", "training", "hyperparameter"]
    site_words = ["how to use", "how do i use", "this site", "this app", "this website", "where do i", "how do i", "click", "search bar", "filter", "watched list", "history", "dark mode", "light mode", "theme", "toggle", "session", "button", "onboarding", "skip", "homepage", "home page", "import", "export", "reset"]
    anime_words = ["anime", "manga", "genre", "synopsis", "similar to", "like ", "recommend", "recommendation", "watch next", "season", "episode", "studio", "shonen", "shojo", "seinen", "isekai", "romance", "action", "mecha", "plot", "character", "naruto", "one piece", "death note", "attack on titan", "jujutsu", "bleach", "demon slayer"]

    is_model = _contains_any(t, model_words)
    is_site = _contains_any(t, site_words)
    is_anime = _contains_any(t, anime_words)
    anime_intent = _contains_any(t, ["similar", "recommend", "suggest", "watch", "like ", "about anime", "anime like", "good anime", "best anime", "popular anime"])

    if is_model and (is_anime or anime_intent):
        return "mixed"
    if is_site and (is_model or is_anime):
        return "mixed"
    if is_model:
        return "model"
    if is_site:
        return "site"
    if is_anime or anime_intent:
        return "anime"
    return "out_of_scope"


def _find_anime_by_text(art: Artifacts, message: str, limit: int = 3) -> list[dict]:
    t = _norm(message)
    candidates = []
    for row in art.anime_by_mal.values():
        title = str(row.get("title") or "")
        nt = _norm(title)
        if not nt:
            continue
        score = 0
        if nt in t or t in nt:
            score = 100 + min(len(nt), 50)
        else:
            tokens = [tok for tok in re.split(r"[^a-z0-9]+", nt) if len(tok) > 2]
            overlap = sum(1 for tok in tokens if tok in t)
            if overlap >= 2:
                score = overlap * 10
        if score > 0:
            candidates.append((score, row))
    candidates.sort(key=lambda x: (-x[0], int(x[1].get("popularity") or 999999)))
    return [c[1] for c in candidates[:limit]]


def _semantic_search(art: Artifacts, message: str, k: int = 5) -> list[dict]:
    # Uses lazy-loaded assets; returns [] when unavailable.
    try:
        index, embed_model = art.get_semantic_assets()
    except Exception:
        logger.exception("chat_semantic_assets_unavailable")
        return []
    if index is None or embed_model is None:
        return []
    try:
        import numpy as np

        q = "Represent this sentence for searching relevant passages: " + message
        emb = embed_model.encode([q], normalize_embeddings=True)
        qf = np.ascontiguousarray(emb, dtype="float32")
        scores, indices = index.search(qf, k)
        out = []
        mal_by_row = art.anime["mal_id"].to_list()
        for idx, score in zip(indices[0].tolist(), scores[0].tolist()):
            if idx < 0 or idx >= len(mal_by_row):
                continue
            mal_id = int(mal_by_row[idx])
            row = art.anime_by_mal.get(mal_id)
            if row:
                out.append({"mal_id": mal_id, "title": row.get("title"), "score": float(score), "genres": row.get("genres"), "synopsis": (row.get("synopsis") or "")[:260]})
        return out
    except Exception:
        logger.exception("chat_semantic_search_failed")
        return []


def answer_message(art: Artifacts, message: str) -> dict[str, Any]:
    """Answer a scoped question using local artifacts and app knowledge."""
    scope = detect_scope(message)
    t = _norm(message)
    logger.info("chat_message scope=%s len=%s", scope, len(message or ""))

    if scope == "out_of_scope":
        return {
            "scope": scope,
            "answer": "I can only help with anime questions, this recommendation system's models/metrics, and how to use this site. Please ask something in one of those areas.",
        }

    parts: list[str] = []
    cited = []

    if scope in ("site", "mixed") or _contains_any(t, ["how", "use", "click", "search", "watched", "history", "dark mode", "skip", "import", "export", "reset"]):
        if _contains_any(t, ["how", "use", "site", "app", "work", "start", "skip", "watched", "history", "dark mode", "chatbot", "import", "export", "reset", "recommend"]):
            parts.append(
                "How to use the site: (1) On Home, pick genres/mood/source or a seed anime, then click Get my recommendations (or Skip for popular/random picks). "
                "(2) Use Reset to clear the form. After recommendations load, the page scrolls to results. "
                "(3) Click any anime card for details and LightGBM reranked recommendations with score explanations. "
                "(4) Mark anime as watched with a 1-10 score; watched/rated titles are excluded from future suggestions. "
                "(5) In My List, export/import your ratings JSON to back up or restore your session. "
                "(6) Use Evaluation for metrics and the theme toggle for dark/light mode."
            )

    if scope in ("model", "mixed") or _contains_any(t, ["model", "metric", "ndcg", "lightgbm", "als", "embedding", "feature"]):
        meta = art.metadata
        vm = meta.get("validation_metrics", {})
        parts.append(
            "Model/metrics: recommendations are produced by candidate generation + a LightGBM LambdaRank reranker. "
            f"Reranker validation (group-aware split, no seed leakage): NDCG@5={vm.get('val_ndcg@5', 'n/a'):.4f}, NDCG@10={vm.get('val_ndcg@10', 'n/a'):.4f} (best iteration {vm.get('best_iteration', 'n/a')}). "
            "Features used (in order): genre_jaccard, shared_genre_count, seed_pop, cand_pop, pop_diff, weighted_score, als_score, metadata_encoding_score, embedding_score. "
            "Top feature importances by gain: embedding_score, weighted_score, pop_diff, cand_pop, als_score, metadata_encoding_score, genre_jaccard, shared_genre_count, seed_pop. "
            "Offline component eval (419 queries): ALS NDCG@k 0.1619 / P@k 0.1255; blended RRF NDCG@k 0.1915 / P@k 0.1571 (see Evaluation page for full table and definitions)."
        )

    if scope in ("anime", "mixed") or (not parts):
        matches = _find_anime_by_text(art, message, limit=3)
        semantic = _semantic_search(art, message, k=5) if not matches else []
        if matches:
            m = matches[0]
            mal_id = int(m["mal_id"])
            rec = recommend_for_seed(art, mal_id, top_n=5)
            titles = [r["title"] for r in rec.get("recommendations", [])[:5]]
            parts.append(
                f"Anime match: {m.get('title')} (MAL {mal_id}, genres: {m.get('genres')}). "
                f"Synopsis (short): {(m.get('synopsis') or '')[:320].strip()}"
                + ("..." if len((m.get('synopsis') or '')) > 320 else "")
            )
            if titles:
                parts.append("Top reranked similar picks: " + "; ".join(titles) + ". Open the anime detail page to see per-model scores and explanations.")
            cited.append({"mal_id": mal_id, "title": m.get("title")})
        elif semantic:
            names = [s["title"] for s in semantic[:5] if s.get("title")]
            parts.append("Closest anime matches from the catalog (semantic search): " + "; ".join(names) + ". Click one in the app for details and reranked recommendations.")
            cited.extend([{"mal_id": s["mal_id"], "title": s["title"]} for s in semantic[:5]])
        else:
            if _contains_any(t, ["popular", "top", "trending"]):
                top = art.anime.sort("popularity").head(5).select(["mal_id","title","genres"]).to_dicts()
                parts.append("Popular anime in the catalog: " + "; ".join([f"{r['title']} ({r['genres']})" for r in top]) + ".")
            else:
                parts.append("I can answer anime questions and recommend titles from this catalog. Try asking like: 'Recommend anime similar to Death Note' or name a genre/mood.")

    if not parts:
        parts.append("I can help with anime recommendations, model/metric explanations, and how to use this site.")
    return {"scope": scope, "answer": "\n\n".join(parts), "cited": cited}
