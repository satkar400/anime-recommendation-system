from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
import random

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import polars as pl

from src.recsys.loader import load_artifacts, ARTIFACTS
from src.recsys.recommender import recommend_for_seed, recommend_for_watched, _anime_card
from src.recsys.metrics import evaluation_payload
from src.recsys.chatbot import answer_message
from src.utils.logging import logger

# simple in-memory session store (supplements client-side session/local storage)
SESSIONS: dict[str, dict[str, Any]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    logger.info("- artifacts loaded sucessfully -")
    yield


app = FastAPI(title="Anime Recommender System", version="0.1.0", lifespan=lifespan)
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


class ChatPayload(BaseModel):
    message: str
    session_id: str | None = None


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
        df = df.filter(pl.col("title").str.to_lowercase().str.contains(ql, literal=True) | pl.col("genres").str.to_lowercase().str.contains(ql, literal=True))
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
    return {"items": rows, "total": total, "offset": offset, "limit": limit}


@app.get("/api/anime/{mal_id}")
def get_anime(mal_id: int):
    art = load_artifacts()
    row = art.anime_by_mal.get(int(mal_id))
    if not row:
        raise HTTPException(status_code=404, detail="Anime not found")
    return row


def _region_popular(art, region: str | None, limit: int = 40) -> tuple[list[dict], str]:
    # No explicit region column in artifacts. Use locale/region hint to bias by genre popularity proxy; fallback to global popularity.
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
    label = f"Popular in {region}" if region else "Popular globally"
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
    limit: int = Query(40, ge=1, le=60),
):
    art = load_artifacts()
    # onboarding options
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
        df = df.sort(["popularity", "title"]).head(limit)
        items = df.select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
        mode = "personalized"
        label = "Personalized picks based on your onboarding preferences"
        if not items:
            items, label = _region_popular(art, region, limit)
            mode = "regional_fallback"
    elif skip:
        if region:
            rows, label = _region_popular(art, region, limit)
            items = rows
            mode = "regional_popularity"
        else:
            # no location/region available -> random 40 fallback (per product requirement)
            items = art.anime.sample(min(limit, art.anime.height), seed=random.randint(0, 10_000_000)).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
            label = "Random picks from the catalog (no location/preference available)"
            mode = "random_fallback"
    else:
        # default landing: global popular (still useful) but UI shows onboarding; also provide random40 for explicit fallback
        items = art.anime.sort(["popularity", "title"]).head(limit).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()
        label = "Popular picks to get you started"

    # explicit random-40 fallback payload for the frontend
    random_rows = art.anime.sample(min(40, art.anime.height), seed=random.randint(0, 10_000_000)).select(["mal_id","title","genres","source","popularity","url","image_url","synopsis"]).to_dicts()

    def clean(rows):
        out = []
        for r in rows:
            rr = dict(r)
            rr["mal_id"] = int(rr["mal_id"])
            rr["synopsis"] = (rr.get("synopsis") or "")[:280]
            out.append(rr)
        return out

    return {
        "mode": mode,
        "label": label,
        "items": clean(items),
        "random_fallback": clean(random_rows),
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
def recommendations(mal_id: int, top_n: int = Query(10, ge=1, le=30)):
    art = load_artifacts()
    if int(mal_id) not in art.anime_by_mal:
        raise HTTPException(status_code=404, detail="Anime not found")
    return recommend_for_seed(art, int(mal_id), top_n=top_n)


@app.post("/api/recommendations/session")
def recommendations_for_session(payload: SessionPayload):
    art = load_artifacts()
    watched = [w.model_dump() for w in payload.watched]
    # persist session
    SESSIONS[payload.session_id] = {
        "watched": watched,
        "clicked_ids": payload.clicked_ids[-200:],
        "search_history": payload.search_history[-100:],
    }
    result = recommend_for_watched(art, watched, top_n=payload.top_n)
    result["session_id"] = payload.session_id
    return result


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    return {"session_id": session_id, "state": SESSIONS.get(session_id, {"watched": [], "clicked_ids": [], "search_history": []})}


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
    # keep lightweight session chat count
    if payload.session_id:
        s = SESSIONS.setdefault(payload.session_id, {"watched": [], "clicked_ids": [], "search_history": []})
        s["chat_count"] = int(s.get("chat_count", 0)) + 1
    return answer_message(art, msg)


# --- static frontend ---
STATIC_DIR = ARTIFACTS.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Anime Recommender API running. Frontend not built."}
