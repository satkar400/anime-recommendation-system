from __future__ import annotations

from typing import Any
import math
import numpy as np
import polars as pl
import sys

from .loader import Artifacts
from src.utils.exception import CustomException


MODEL_SCORE_COLS = ["weighted_score", "als_score", "metadata_encoding_score", "embedding_score"]


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception as e:
        raise CustomException(e,sys)
        # return None


def _anime_card(art: Artifacts, mal_id: int) -> dict:
    row = art.anime_by_mal.get(int(mal_id), {})
    return {
        "mal_id": int(mal_id),
        "title": row.get("title") or f"Anime {mal_id}",
        "synopsis": row.get("synopsis") or "",
        "genres": row.get("genres") or "",
        "source": row.get("source") or "",
        "genre_source": row.get("genre_source") or "",
        "popularity": row.get("popularity"),
        "url": row.get("url") or f"https://myanimelist.net/anime/{int(mal_id)}",
        "image_url": row.get("image_url") or "",
    }


def explain_recommendation(seed: dict, cand: dict, feat: dict[str, float], rerank_score: float) -> str:
    reasons = []
    gj = feat.get("genre_jaccard", 0.0) or 0.0
    shared = int(feat.get("shared_genre_count", 0) or 0)
    if shared > 0:
        reasons.append(f"shares {shared} genre/source tag(s) with {seed.get('title')} (genre jaccard {gj:.2f})")
    emb = feat.get("embedding_score")
    meta = feat.get("metadata_encoding_score")
    als = feat.get("als_score")
    ws = feat.get("weighted_score")
    # pick strongest model signals
    signals = [
        ("semantic embedding similarity", emb),
        ("metadata/profile similarity", meta),
        ("collaborative ALS signal", als),
        ("blended candidate score", ws),
    ]
    signals = [(n, v) for n, v in signals if v is not None]
    signals.sort(key=lambda x: x[1], reverse=True)
    top_signals = [f"{n} ({v:.3f})" for n, v in signals[:2] if v > 0]
    if top_signals:
        reasons.append("strong " + " and ".join(top_signals))
    pop_diff = feat.get("pop_diff")
    if pop_diff is not None:
        if abs(pop_diff) < 800:
            reasons.append("similar popularity tier")
        elif pop_diff < 0:
            reasons.append("more popular than the seed (easier entry point)")
        else:
            reasons.append("more niche than the seed")
    if not reasons:
        reasons.append("ranked highly by the LightGBM reranker from combined model signals")
    return f"Recommended because it " + "; ".join(reasons) + f". Reranker score: {rerank_score:.4f}."


def recommend_for_seed(art: Artifacts, seed_mal_id: int, top_n: int = 10) -> dict:
    seed_mal_id = int(seed_mal_id)
    seed = _anime_card(art, seed_mal_id)
    cand_df = art.get_candidates(seed_mal_id)
    if cand_df.is_empty():
        return {
            "seed": seed,
            "recommendations": [],
            "metrics": empty_metrics(),
            "note": "No precomputed candidates found for this anime in artifacts; showing popularity fallback may be used by UI.",
        }

    feat_df = cand_df.select(art.feature_cols)
    # LightGBM booster was saved with generic feature names; pass numpy in metadata order.
    scores = art.booster.predict(feat_df.to_numpy())
    ranked = (
        cand_df.with_columns(pl.Series("rerank_score", scores, dtype=pl.Float64))
        .sort(["rerank_score", "weighted_score"], descending=[True, True])
        .head(max(1, min(int(top_n), 50)))
    )

    recs = []
    for row in ranked.to_dicts():
        cid = int(row["candidate_anime_id"])
        card = _anime_card(art, cid)
        feat = {c: _safe_float(row.get(c)) for c in art.feature_cols}
        model_scores = {
            "reranker_score": _safe_float(row.get("rerank_score")),
            **{k: _safe_float(row.get(k)) for k in MODEL_SCORE_COLS},
            "genre_jaccard": _safe_float(row.get("genre_jaccard")),
            "shared_genre_count": _safe_float(row.get("shared_genre_count")),
        }
        recs.append({
            **card,
            "model_scores": model_scores,
            "explanation": explain_recommendation(seed, card, {k: (v or 0.0) for k, v in feat.items()}, float(row.get("rerank_score") or 0.0)),
            "why": {
                "genre_jaccard": feat.get("genre_jaccard"),
                "shared_genre_count": feat.get("shared_genre_count"),
                "seed_popularity": feat.get("seed_pop"),
                "candidate_popularity": feat.get("cand_pop"),
                "popularity_diff": feat.get("pop_diff"),
            },
        })

    metrics = compute_batch_metrics(art, seed_mal_id, recs)
    return {"seed": seed, "recommendations": recs, "metrics": metrics}


def _confidence_from_score(score: float, alpha: float = 1.0) -> float:
    if score <= 4.0:
        return 0.0
    return 1.0 + alpha * (float(score) - 4.0)


def recommend_for_watched(art: Artifacts, watched: list[dict], top_n: int = 10) -> dict:
    # watched: [{mal_id, score}]
    cleaned = []
    for w in watched:
        try:
            mid = int(w.get("mal_id"))
            sc = float(w.get("score", 7))
        except Exception:
            continue
        if mid in art.anime_by_mal:
            cleaned.append({"mal_id": mid, "score": max(1.0, min(10.0, sc)), "confidence": _confidence_from_score(sc)})
    if not cleaned:
        return {"seed": None, "recommendations": [], "metrics": empty_metrics(), "note": "No valid watched anime with scores provided."}

    watched_ids = {w["mal_id"] for w in cleaned}
    agg: dict[int, dict] = {}

    # Primary: aggregate reranker-scored candidates from watched seeds (artifact-grounded)
    for w in cleaned:
        conf = w["confidence"]
        if conf <= 0:
            conf = 0.25  # still include low-rated as weak signal of exposure
        base = recommend_for_seed(art, w["mal_id"], top_n=30)
        for rec in base.get("recommendations", []):
            cid = int(rec["mal_id"])
            if cid in watched_ids:
                continue
            rr = float((rec.get("model_scores") or {}).get("reranker_score") or 0.0)
            score = conf * rr
            slot = agg.setdefault(cid, {"mal_id": cid, "score": 0.0, "support": 0, "best": rec, "seed_titles": []})
            slot["score"] += score
            slot["support"] += 1
            slot["seed_titles"].append(base["seed"]["title"])
            # keep best-scoring explanation/score payload
            if rr >= float((slot["best"].get("model_scores") or {}).get("reranker_score") or 0.0):
                slot["best"] = rec

    # Optional ALS blend when model is loadable
    als_recs = _als_recommend_for_watched(art, cleaned, top_n=30)
    for cid, als_score in als_recs:
        if cid in watched_ids:
            continue
        slot = agg.setdefault(cid, {"mal_id": cid, "score": 0.0, "support": 0, "best": None, "seed_titles": []})
        slot["score"] += 0.15 * float(als_score)  # small blend; reranker is primary
        slot["support"] += 1
        if slot["best"] is None:
            card = _anime_card(art, cid)
            slot["best"] = {**card, "model_scores": {"reranker_score": None, "als_score": float(als_score)}, "explanation": "Recommended from ALS collaborative filtering based on your watched/rated titles.", "why": {}}

    ranked = sorted(agg.values(), key=lambda x: (x["score"], x["support"]), reverse=True)[: max(1, min(int(top_n), 50))]
    recs = []
    for item in ranked:
        rec = dict(item["best"])
        ms = dict(rec.get("model_scores") or {})
        ms["personalized_score"] = round(item["score"], 6)
        ms["support_count"] = item["support"]
        rec["model_scores"] = ms
        if item["support"] > 1:
            rec["explanation"] = rec.get("explanation", "") + f" Also supported by {item['support']} of your watched titles."
        recs.append(rec)

    metrics = compute_batch_metrics(art, None, recs, watched_ids=watched_ids)
    return {
        "seed": None,
        "watched": [{"mal_id": w["mal_id"], "score": w["score"], "title": art.anime_by_mal.get(w["mal_id"], {}).get("title")} for w in cleaned],
        "recommendations": recs,
        "metrics": metrics,
    }


def _als_recommend_for_watched(art: Artifacts, watched: list[dict], top_n: int = 30) -> list[tuple[int, float]]:
    model = art.als_model
    if model is None:
        return []
    try:
        from scipy.sparse import csr_matrix  # type: ignore
    except Exception:
        return []
    try:
        num_items = model.item_factors.shape[0]
        cols = []
        vals = []
        for w in watched:
            idx = art.mal_to_idx.get(int(w["mal_id"]))
            if idx is None or idx < 0 or idx >= num_items:
                continue
            conf = _confidence_from_score(float(w["score"]))
            if conf > 0:
                cols.append(int(idx))
                vals.append(float(conf))
        if not cols:
            return []
        rows = np.zeros(len(cols), dtype=np.int32)
        mat = csr_matrix((np.array(vals, dtype=np.float32), (rows, np.array(cols, dtype=np.int32))), shape=(1, num_items))
        item_ids, scores = model.recommend(userid=0, user_items=mat, N=top_n, filter_already_liked_items=True, recalculate_user=True)
        out = []
        for item_id, score in zip(item_ids, scores):
            mal_id = art.idx_to_mal.get(int(item_id))
            if mal_id is not None:
                out.append((int(mal_id), float(score)))
        return out
    except Exception:
        return []


def empty_metrics() -> dict:
    return {
        "count": 0,
        "avg_genre_jaccard_vs_seed": None,
        "avg_genre_jaccard_within_list": None,
        "avg_shared_genres_vs_seed": None,
        "avg_reranker_score": None,
        "score_spread": None,
        "diversity_genre": None,
        "novelty_popularity_percentile": None,
    }


def _genres_set(art: Artifacts, mal_id: int) -> set[str]:
    row = art.anime_by_mal.get(int(mal_id), {})
    raw = row.get("genres") or ""
    return {g.strip() for g in str(raw).split(",") if g.strip()}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def compute_batch_metrics(art: Artifacts, seed_mal_id: int | None, recs: list[dict], watched_ids: set[int] | None = None) -> dict:
    if not recs:
        return empty_metrics()
    seed_genres = _genres_set(art, seed_mal_id) if seed_mal_id is not None else set()
    rec_genres = [_genres_set(art, int(r["mal_id"])) for r in recs]
    vs_seed = [_jaccard(seed_genres, g) for g in rec_genres] if seed_genres else []
    within = []
    for i in range(len(rec_genres)):
        for j in range(i + 1, len(rec_genres)):
            within.append(_jaccard(rec_genres[i], rec_genres[j]))
    shared_vs_seed = []
    if seed_genres:
        for g in rec_genres:
            shared_vs_seed.append(len(seed_genres & g))

    rerank_scores = [float((r.get("model_scores") or {}).get("reranker_score")) for r in recs if (r.get("model_scores") or {}).get("reranker_score") is not None]
    # novelty: higher popularity number means less popular in MAL ordering; normalize by max
    pops = [float(r.get("popularity")) for r in recs if r.get("popularity") is not None]
    max_pop = float(art.anime["popularity"].max()) if "popularity" in art.anime.columns else 30000.0
    novelty = float(np.mean([p / max_pop for p in pops])) if pops else None  # 0=famous,1=niche

    return {
        "count": len(recs),
        "avg_genre_jaccard_vs_seed": round(float(np.mean(vs_seed)), 4) if vs_seed else None,
        "avg_genre_jaccard_within_list": round(float(np.mean(within)), 4) if within else None,
        "avg_shared_genres_vs_seed": round(float(np.mean(shared_vs_seed)), 4) if shared_vs_seed else None,
        "avg_reranker_score": round(float(np.mean(rerank_scores)), 4) if rerank_scores else None,
        "score_spread": round(float(np.max(rerank_scores) - np.min(rerank_scores)), 4) if len(rerank_scores) > 1 else (0.0 if rerank_scores else None),
        "diversity_genre": round(1.0 - float(np.mean(within)), 4) if within else None,
        "novelty_popularity_percentile": round(novelty, 4) if novelty is not None else None,
        "watched_excluded": len(watched_ids) if watched_ids else 0,
    }
