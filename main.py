import os
import sys
import uuid

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config.config import STATIC_DIR
from src.services.chat import ChatService
from src.services.recommender import RecommenderService
from src.session import SessionProfile, SessionStore
from src.utils.exception import CustomException
from src.utils.logging import logger

load_dotenv()

logger.info("----- Main.py File Initiated -----")

SESSION_COOKIE = "recsys_session"
SESSION_MAX_AGE = 60 * 60 * 24 * 30  # 30 days

# ------------------------------------------------------------------ app state


reco: RecommenderService | None = None
sessions: SessionStore | None = None
chat: ChatService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):

    '''
    Loading Machine Learning artifacts: data, als_model, lightgbm_reranker 
    and similarity matrix
    '''

    global reco, sessions, chat
    logger.info("Loading machine-learning artifacts (this happens once)...")
    try:
        reco = RecommenderService()
        sessions = SessionStore(reco)
        chat = ChatService(reco, sessions)
        logger.info("Artifacts loaded successfully.")
    except Exception as e:
        custom_error = CustomException(e, sys)
        logger.error(custom_error)
        raise
    yield
    reco = sessions = chat = None


app = FastAPI(
    title="Anime Recommendation API",
    description="Generating and ranking anime recommendations using ALS, content "
                "similarity and LightGBM, with real-time personalization.",
    version="2.0.0",
    lifespan=lifespan,
)

# Allow the Netlify-hosted frontend to call this API cross-origin.
_allowed_origins = os.getenv("ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _allowed_origins.split(",") if o.strip()] or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def no_store_api(request: Request, call_next):
    """Never let browsers cache API responses so the UI always shows fresh data."""
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


# ------------------------------------------------------------------- requests
class SurveyItem(BaseModel):
    mal_id: int | None = None
    title: str | None = None
    score: float = Field(ge=1, le=10)


class SurveyRequest(BaseModel):
    items: list[SurveyItem]


class RecommendRequest(BaseModel):
    title: str


class EventRequest(BaseModel):
    type: str
    mal_id: int | None = None
    query: str | None = None
    ref: str | None = None
    score: float | None = Field(default=None, ge=0, le=10)


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []


# ------------------------------------------------------------------- session
def get_session(request: Request, response: Response) -> SessionProfile:
    sid = request.cookies.get(SESSION_COOKIE)
    if not sid:
        sid = uuid.uuid4().hex
        response.set_cookie(
            SESSION_COOKIE, sid, httponly=True, samesite="lax", max_age=SESSION_MAX_AGE
        )
    return sessions.get_or_create(sid)


def _resolve_mal_id(mal_id: int | None, title: str | None) -> int:
    if mal_id is not None and reco.by_mal.get(int(mal_id)) is not None:
        return int(mal_id)
    if title:
        resolved = reco.resolve_title(title)
        if resolved is not None:
            return resolved
    raise HTTPException(status_code=404, detail=f"Anime not found: {title or mal_id}")


# --------------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "sessions": sessions.count() if sessions else 0}


@app.get("/api/search")
def search(q: str = Query(default=""), limit: int = Query(default=10, ge=1, le=50)):
    return {"results": reco.search(q, limit)}


@app.get("/api/anime/{mal_id}")
def anime_detail(mal_id: int, request: Request, response: Response):
    profile = get_session(request, response)
    info = reco.get_anime(mal_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Anime not found")
    # record a page visit for real-time re-ranking
    profile.record_event("anime_view", mal_id=mal_id)
    return {
        "anime": info,
        "related": reco.related(mal_id, n=10),
    }


@app.post("/api/survey")
def submit_survey(payload: SurveyRequest, request: Request, response: Response):
    profile = get_session(request, response)
    accepted, rejected = [], []

    # The survey is the canonical list of explicit ratings: drop any prior
    # rating that is no longer submitted so removals propagate to the feed.
    submitted_ids = []
    for item in payload.items:
        try:
            submitted_ids.append(_resolve_mal_id(item.mal_id, item.title))
        except HTTPException:
            rejected.append(item.title or item.mal_id)
    for mal_id in list(profile.rated):
        if mal_id not in submitted_ids:
            profile.unrate(mal_id)

    for item in payload.items:
        try:
            mal_id = _resolve_mal_id(item.mal_id, item.title)
            profile.rate(mal_id, item.score)
            accepted.append({"mal_id": mal_id, "title": reco.rows[mal_id]["title"], "score": item.score})
        except HTTPException:
            pass
    profile.survey_taken = bool(accepted)
    return {
        "accepted": accepted,
        "rejected": rejected,
        "recommendations": reco.recommend_for_profile(profile, n=15),
    }


@app.get("/api/recommendations")
def recommendations(request: Request, response: Response,
                    limit: int = Query(default=15, ge=1, le=50)):
    profile = get_session(request, response)
    return {"recommendations": reco.recommend_for_profile(profile, n=limit)}


@app.post("/api/recommend")
def recommend_title(payload: RecommendRequest):
    """Legacy title-based recommendation (kept for compatibility)."""
    recs = reco.recommend_for_title(payload.title)
    if not recs:
        raise HTTPException(status_code=404, detail=f"Anime not found: {payload.title}")
    return {"recommendations": recs}


@app.post("/api/events")
def record_event(payload: EventRequest, request: Request, response: Response):
    profile = get_session(request, response)
    profile.record_event(
        etype=payload.type,
        mal_id=payload.mal_id,
        query=payload.query,
        ref=payload.ref,
        score=payload.score,
    )
    return {"ok": True}


@app.get("/api/profile")
def get_profile(request: Request, response: Response):
    profile = get_session(request, response)
    return profile.summary()


@app.post("/api/reset")
def reset_profile(request: Request, response: Response):
    """Clear the session's survey, ratings and interaction history."""
    sid = request.cookies.get(SESSION_COOKIE)
    if sid:
        sessions.reset(sid)
    else:
        sid = uuid.uuid4().hex
        response.set_cookie(
            SESSION_COOKIE, sid, httponly=True, samesite="lax", max_age=SESSION_MAX_AGE
        )
    return {"ok": True, "reset": True}


@app.post("/api/chat")
def chat_endpoint(payload: ChatRequest, request: Request, response: Response):
    profile = get_session(request, response)
    messages = [*payload.history, {"role": "user", "content": payload.message}]
    return chat.chat(messages, profile)


# --------------------------------------------------------------- static frontend
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
