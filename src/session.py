"""In-memory per-session user profiles with real-time incremental feedback."""

import threading
import time
import uuid

import numpy as np

from src.utils.logging import logger

# Implicit feedback weights applied when no explicit score is provided.
EVENT_WEIGHTS = {
    "anime_view": 0.3,               # visiting an anime landing page
    "anime_click": 0.6,              # clicking a recommendation card
    "recommendation_impression": 0.05,
    "search": 0.0,
}

MAX_EVENTS = 300


class SessionProfile:
    """Tracks a single anonymous user's preference state."""

    def __init__(self, reco):
        self.reco = reco
        self.sid = uuid.uuid4().hex
        self.rated: dict[int, float] = {}                      # mal_id -> score (1-10)
        self.user_vec = np.zeros(reco.item_factors.shape[1], dtype=np.float32)
        self.vec_weight = 0.0
        self.content_vec = np.zeros(reco.n_items, dtype=np.float32)
        self.content_weight = 0.0
        self.events: list[dict] = []
        self.created_at = time.time()
        self.survey_taken = False

    @property
    def empty(self) -> bool:
        return self.vec_weight <= 0

    def apply_feedback(self, mal_id: int, weight: float) -> bool:
        """Incrementally update the collab user-vector and content vector."""
        if weight <= 0:
            return False
        idx = self.reco.by_mal.get(int(mal_id))
        if idx is None:
            return False
        self.user_vec += self.reco.item_factors[int(mal_id)] * weight
        self.vec_weight += weight
        self.content_vec += self.reco.sim[idx] * weight
        self.content_weight += weight
        return True

    def record_event(self, etype: str, mal_id: int | None = None,
                     query: str | None = None, ref: str | None = None,
                     score: float | None = None) -> None:
        weight = score if score is not None else EVENT_WEIGHTS.get(etype, 0.0)
        if mal_id is not None:
            self.apply_feedback(int(mal_id), weight)
        self.events.append({
            "type": etype,
            "mal_id": mal_id,
            "query": query,
            "ref": ref,
            "score": score,
            "ts": time.time(),
        })
        if len(self.events) > MAX_EVENTS:
            self.events = self.events[-MAX_EVENTS:]

    def rate(self, mal_id: int, score: float) -> bool:
        """Explicit survey rating, normalized to [0.1, 1.0]."""
        mal_id = int(mal_id)
        score = max(1.0, min(10.0, float(score)))
        self.rated[mal_id] = score
        self.survey_taken = True
        ok = self.apply_feedback(mal_id, score / 10.0)
        self.events.append({
            "type": "survey_rating", "mal_id": mal_id, "score": score, "ts": time.time(),
        })
        return ok

    def unrate(self, mal_id: int) -> bool:
        """Remove a rating and roll back its feedback contribution."""
        mal_id = int(mal_id)
        if mal_id not in self.rated:
            return False
        score = self.rated.pop(mal_id)
        idx = self.reco.by_mal.get(mal_id)
        if idx is not None:
            w = score / 10.0
            self.user_vec -= self.reco.item_factors[mal_id] * w
            self.vec_weight -= w
            self.content_vec -= self.reco.sim[idx] * w
            self.content_weight -= w
        return True

    def summary(self) -> dict:
        rated = []
        for m, s in self.rated.items():
            row = self.reco.rows.get(int(m))
            rated.append({"mal_id": m, "score": s, "title": row["title"] if row else None})
        return {
            "survey_taken": self.survey_taken,
            "rated": rated,
            "n_events": len(self.events),
            "last_events": self.events[-20:],
        }


class SessionStore:
    """Thread-safe registry of session profiles."""

    def __init__(self, reco):
        self.reco = reco
        self._sessions: dict[str, SessionProfile] = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> SessionProfile:
        with self._lock:
            profile = self._sessions.get(session_id)
            if profile is None:
                profile = SessionProfile(self.reco)
                self._sessions[session_id] = profile
                logger.debug("created session %s", session_id[:8])
            return profile

    def get(self, session_id: str) -> SessionProfile | None:
        with self._lock:
            return self._sessions.get(session_id)

    def reset(self, session_id: str) -> SessionProfile:
        """Replace the session's profile with a fresh, empty one."""
        with self._lock:
            profile = SessionProfile(self.reco)
            profile.sid = session_id
            self._sessions[session_id] = profile
            logger.debug("reset session %s", session_id[:8])
            return profile

    def count(self) -> int:
        return len(self._sessions)
