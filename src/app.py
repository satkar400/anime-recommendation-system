"""FastAPI application for the AniRec recommendation system."""

from __future__ import annotations

import logging
import os
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.recsys.chatbot import answer_message
from src.recsys.loader import Artifacts, get_artifacts_dir, load_artifacts
from src.recsys.metrics import evaluation_payload
from src.recsys.recommender import recommend_for_seed, recommend_for_watched

logger = logging.getLogger(__name__)

# Simple in-memory session store (supplements client-side localStorage).
SESSIONS: dict[str, dict[str, Any]] = {}


def _parse_exclude_ids(raw: str | None) -> set[int]:
    """Parse comma-separated mal_ids, ignoring malformed values."""
    if not raw:
        return set()
    out: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            logger.debug("exclude_id_parse_skipped value=%s", part)
    return out


def _session_watched_ids(session_id: str | None) -> set[int]:
    if not session_id:
        return set()
    session = SESSIONS.get(session_id) or {}
    watched = session.get("watched") or []
    ids: set[int] = set()
    for item in watched:
        try:
            ids.add(int(item.get("mal_id")))
        except Exception:
            continue
    return ids


def _normalize_watched_items(items: list[Any]) -> list[dict[str, Any]]:
    """Validate/normalize watched rating items from API payloads."""
    normalized: list[dict[str, Any]] = []
    for item in items:
        try:
            if isinstance(item, WatchedItem):
                mal_id = int(item.mal_id)
                score = float(item.score)
                title = None
            elif isinstance(item, dict):
                mal_id = int(item.get("mal_id"))
                score = float(item.get("score", 7))
                title = item.get("title")
            else:
                continue
            if mal_id <= 0:
                continue
            score = max(1.0, min(10.0, score))
            entry = {"mal_id": mal_id, "score": score}
            if isinstance(title, str) and title.strip():
                entry["title"] = title.strip()[:200]
            normalized.append(entry)
        except Exception:
            logger.debug("watched_item_skipped item=%r", item)
    # Keep last rating for a given mal_id.
    dedup: dict[int, dict[str, Any]] = {}
    for item in normalized:
        dedup[int(item["mal_id"])] = item
    return list(dedup.values())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load artifacts on startup."""
    artifacts = load_artifacts()
    # logger.info(
        # "artifacts_loaded catalog=%s seeds=%s artifacts_dir=%s",
        # artifacts.anime.height,
        # len(artifacts.all_seed_ids),
        # get_artifacts_dir(),
    # )
    yield


app = FastAPI(title="Anime Recommender System", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WatchedItem(BaseModel):
    mal_id: int
    score: float = Field(ge=1, le=10)


class SessionPayload(BaseModel):
    session_id: str = "default"
    watched: list[WatchedItem] = []
    clicked_ids: list[int] = []
    search_history: list[str] = []
    top_n: int = 10
    exclude_ids: list[int] = []


class ChatPayload(BaseModel):
    message: str
    session_id: str | None = None


class ImportRatingsPayload(BaseModel):
    session_id: str = "default"
    watched: list[dict[str, Any]] = []
    clicked_ids: list[int] = []
    search_history: list[str] = []
    merge: bool = True


@app.get("/api/health")
def health():
    art = load_artifacts()
    return {
        "ok": True,
        "catalog_size": art.anime.height,
        "seeds_with_candidates": len(art.all_seed_ids),
        "als_loaded": art.als_model is not None,
        "faiss_loaded": art.faiss_index is not None,
        "embed_model_loaded": art.embed_model is not None,
        "artifacts_dir": str(art.artifacts_dir),
    }


@app.get("/api/anime")
def list_anime(
    q: str = "",
    genre: str = "",
    source: str = "",
    sort: str = "popularity",
    limit: int = Query(40, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    art = load_artifacts()
    df = art.anime
    if q:
        ql = q.lower().strip()
        df = df.filter(
            pl.col("title").str.to_lowercase().str.contains(ql, literal=True)
            | pl.col("genres").str.to_lowercase().str.contains(ql, literal=True)
        )
    if genre:
        df = df.filter(pl.col("genres").fill_null("").str.to_lowercase().str.contains(genre.lower(), literal=True))
    if source:
        df = df.filter(pl.col("source").fill_null("").str.to_lowercase() == source.lower())
    if sort == "title":
        df = df.sort("title")
    else:
        df = df.sort(["popularity", "title"], descending=[False, False])
    total = df.height
    rows = df.slice(offset, limit).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
    for r in rows:
        r["mal_id"] = int(r["mal_id"])
        r["synopsis"] = (r.get("synopsis") or "")[:280]
    # logger.info("anime_list q=%r genre=%r source=%r sort=%s total=%s returned=%s", q, genre, source, sort, total, len(rows))
    return {"items": rows, "total": total, "offset": offset, "limit": limit}


@app.get("/api/anime/{mal_id}")
def get_anime(mal_id: int):
    art = load_artifacts()
    row = art.anime_by_mal.get(int(mal_id))
    if not row:
        logger.warning("anime_not_found mal_id=%s", mal_id)
        raise HTTPException(status_code=404, detail="Anime not found")
    return row


def _region_popular(art: Artifacts, region: str | None, limit: int = 40) -> tuple[list[dict], str]:
    # No explicit region column in artifacts; use locale/region hint as a genre-preference proxy.
    region = (region or "").upper().strip()
    region_genre_map = {
        "JP": ["Action", "Drama", "Fantasy"],
        "KR": ["Romance", "Drama", "Action"],
        "US": ["Action", "Comedy", "Fantasy"],
        "CA": ["Action", "Comedy", "Fantasy"],
        "GB": ["Action", "Drama", "Comedy"],
        "FR": ["Drama", "Romance", "Fantasy"],
        "DE": ["Action", "Drama", "Sci-Fi"],
        "BR": ["Action", "Adventure", "Fantasy"],
        "MX": ["Action", "Adventure", "Romance"],
        "IN": ["Action", "Romance", "Drama"],
        "PH": ["Action", "Romance", "Comedy"],
        "ID": ["Action", "Romance", "Fantasy"],
        "AU": ["Action", "Comedy", "Adventure"],
    }
    genres = region_genre_map.get(region)
    df = art.anime
    if genres:
        expr = None
        for g in genres:
            cond = pl.col("genres").fill_null("").str.contains(g, literal=True)
            expr = cond if expr is None else (expr | cond)
        filtered = df.filter(expr).sort(["popularity", "title"]).head(limit)
        if filtered.height >= 10:
            rows = filtered.select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
            return rows, f"Popular in {region} (genre-preference proxy; no region field in dataset)"
    rows = df.sort(["popularity", "title"]).head(limit).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
    return rows, "Global popularity (fallback)"


@app.get("/api/home")
def home(
    region: str = "",
    skip: bool = False,
    seed_genres: str = "",
    seed_mood: str = "",
    seed_source: str = "",
    session_id: str = "",
    exclude: str = "",
    limit: int = Query(40, ge=1, le=60),
):
    art = load_artifacts()
    moods = ["Feel-good", "Dark", "Epic", "Cozy", "Mind-bending", "Romantic", "Hype"]
    mood_genre_map = {
        "Feel-good": ["Comedy", "Slice of Life"],
        "Dark": ["Drama", "Suspense", "Horror"],
        "Epic": ["Action", "Adventure", "Fantasy"],
        "Cozy": ["Slice of Life", "Comedy"],
        "Mind-bending": ["Mystery", "Suspense", "Sci-Fi"],
        "Romantic": ["Romance", "Drama"],
        "Hype": ["Action", "Sports"],
    }

    selected_genres = [g.strip() for g in seed_genres.split(",") if g.strip()]
    mood = seed_mood.strip()
    if mood in mood_genre_map:
        for g in mood_genre_map[mood]:
            if g not in selected_genres:
                selected_genres.append(g)

    excluded = _parse_exclude_ids(exclude) | _session_watched_ids(session_id)
    mode = "onboarding"
    items: list[dict] = []
    label = ""

    if selected_genres or seed_source:
        df = art.anime
        expr = None
        for g in selected_genres:
            cond = pl.col("genres").fill_null("").str.contains(g, literal=True)
            expr = cond if expr is None else (expr | cond)
        if expr is not None:
            df = df.filter(expr)
        if seed_source:
            df = df.filter(pl.col("source").fill_null("").str.to_lowercase() == seed_source.lower())
        df = df.sort(["popularity", "title"])
        rows = df.select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
        items = [r for r in rows if int(r["mal_id"]) not in excluded][:limit]
        mode = "personalized"
        label = "Personalized picks based on your onboarding preferences"
        if not items:
            fallback_rows, label = _region_popular(art, region, limit * 2)
            items = [r for r in fallback_rows if int(r["mal_id"]) not in excluded][:limit]
            mode = "regional_fallback"
    elif skip:
        rows, label = _region_popular(art, region, limit * 2)
        items = [r for r in rows if int(r["mal_id"]) not in excluded][:limit]
        mode = "regional_popularity" if region else "random_fallback"
        if not items:
            rows = art.anime.sample(min(limit * 2, art.anime.height), seed=random.randint(0, 10_000_000)).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
            items = [r for r in rows if int(r["mal_id"]) not in excluded][:limit]
            label = "Random picks from the catalog (no location/preference available)"
            mode = "random_fallback"
    else:
        rows = art.anime.sort(["popularity", "title"]).head(limit * 2).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
        items = [r for r in rows if int(r["mal_id"]) not in excluded][:limit]
        label = "Popular picks to get you started"

    random_rows = art.anime.sample(min(60, art.anime.height), seed=random.randint(0, 10_000_000)).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
    random_fallback = [r for r in random_rows if int(r["mal_id"]) not in excluded][:40]

    def clean(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            rr = dict(r)
            rr["mal_id"] = int(rr["mal_id"])
            rr["synopsis"] = (rr.get("synopsis") or "")[:280]
            out.append(rr)
        return out

    # logger.info("home mode=%s region=%s excluded=%s returned=%s", mode, region, len(excluded), len(items))
    return {
        "mode": mode,
        "label": label,
        "items": clean(items),
        "random_fallback": clean(random_fallback),
        "onboarding_options": {
            "genres": art.genres[:40],
            "sources": art.sources[:20],
            "moods": moods,
        },
        "notes": {
            "region_used": region or None,
            "region_strategy": "Browser locale/region mapped to genre-popularity proxy; falls back to global popularity; random 40 always available.",
        },
    }


@app.get("/api/recommendations/{mal_id}")
def recommendations(
    mal_id: int,
    top_n: int = Query(10, ge=1, le=30),
    exclude: str = "",
    session_id: str = "",
):
    art = load_artifacts()
    if int(mal_id) not in art.anime_by_mal:
        raise HTTPException(status_code=404, detail="Anime not found")
    excluded = _parse_exclude_ids(exclude) | _session_watched_ids(session_id)
    result = recommend_for_seed(art, int(mal_id), top_n=top_n, exclude_ids=excluded)
    result["excluded_count"] = len(excluded)
    return result


@app.post("/api/recommendations/session")
def recommendations_for_session(payload: SessionPayload):
    art = load_artifacts()
    watched = _normalize_watched_items(payload.watched)
    excluded = {int(x) for x in (payload.exclude_ids or [])}
    # Persist session state (including watched ratings) so it can be restored/synced.
    SESSIONS[payload.session_id] = {
        "watched": watched,
        "clicked_ids": [int(x) for x in payload.clicked_ids[-200:] if isinstance(x, int) or str(x).strip().lstrip("-").isdigit()],
        "search_history": [str(x) for x in payload.search_history[-100:] if str(x).strip()],
    }
    result = recommend_for_watched(art, watched, top_n=payload.top_n, exclude_ids=excluded)
    result["session_id"] = payload.session_id
    result["excluded_count"] = len(excluded | {w["mal_id"] for w in watched})
    # logger.info("session_recommendations session_id=%s watched=%s returned=%s", payload.session_id, len(watched), len(result.get("recommendations", [])))
    return result


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    state = SESSIONS.get(session_id)
    if not state:
        # Graceful default for missing server session (client may still have localStorage).
        state = {"watched": [], "clicked_ids": [], "search_history": []}
    return {"session_id": session_id, "state": state}


@app.post("/api/session/import")
def import_session(payload: ImportRatingsPayload):
    """Import/merge watched ratings into server-side session state."""
    watched = _normalize_watched_items(payload.watched)
    existing = SESSIONS.get(payload.session_id, {"watched": [], "clicked_ids": [], "search_history": []})
    if payload.merge and existing.get("watched"):
        merged: dict[int, dict[str, Any]] = {int(w["mal_id"]): w for w in _normalize_watched_items(existing.get("watched", []))}
        for item in watched:
            merged[int(item["mal_id"])] = item
        watched = list(merged.values())
    state = {
        "watched": watched,
        "clicked_ids": [int(x) for x in (payload.clicked_ids or existing.get("clicked_ids", []))[-200:] if str(x).strip().lstrip("-").isdigit()],
        "search_history": [str(x) for x in (payload.search_history or existing.get("search_history", []))[-100:] if str(x).strip()],
    }
    SESSIONS[payload.session_id] = state
    # logger.info("session_import session_id=%s watched=%s merge=%s", payload.session_id, len(watched), payload.merge)
    return {"session_id": payload.session_id, "state": state, "imported_count": len(watched)}


@app.get("/api/evaluation")
def evaluation():
    art = load_artifacts()
    return evaluation_payload(art)


@app.post("/api/chat")
def chat(payload: ChatPayload):
    art = load_artifacts()
    msg = (payload.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message is required")
    if payload.session_id:
        s = SESSIONS.setdefault(payload.session_id, {"watched": [], "clicked_ids": [], "search_history": []})
        s["chat_count"] = int(s.get("chat_count", 0)) + 1
    # logger.info("chat_request session_id=%s msg_len=%s", payload.session_id, len(msg))
    return answer_message(art, msg)


# --- static frontend ---
STATIC_DIR = get_artifacts_dir().parent / "static"
if not STATIC_DIR.exists():
    STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Anime Recommender API running. Frontend not built."}
