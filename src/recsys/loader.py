from __future__ import annotations
import sys

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from src.utils.exception import CustomException


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


@dataclass
class Artifacts:
    anime: pl.DataFrame
    top30: pl.DataFrame
    train2969: pl.DataFrame
    holdout7359: pl.DataFrame
    booster: lgb.Booster
    metadata: dict[str, Any]
    feature_cols: list[str]
    mal_to_idx: dict[int, int]
    idx_to_mal: dict[int, int]
    als_model: Any | None
    faiss_index: Any | None
    embed_model: Any | None
    anime_by_mal: dict[int, dict]
    genres: list[str]
    sources: list[str]
    seed_ids_2969: set[int] = field(default_factory=set)
    seed_ids_7359: set[int] = field(default_factory=set)
    all_seed_ids: set[int] = field(default_factory=set)

    def get_candidates(self, seed_mal_id: int) -> pl.DataFrame:
        if seed_mal_id in self.seed_ids_2969:
            return self.train2969.filter(pl.col("seed_anime_id") == seed_mal_id)
        if seed_mal_id in self.seed_ids_7359:
            return self.holdout7359.filter(pl.col("seed_anime_id") == seed_mal_id)
        return self.top30.filter(pl.col("seed_anime_id") == seed_mal_id)


_CACHE: Artifacts | None = None


def _safe_load_als():
    try:
        with open(ARTIFACTS / "als_model_dec_26.pkl", "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            return obj.get("model", obj)
        return obj
    except Exception as e:
        # raise CustomException(e,sys)
        return None


def _safe_load_faiss():
    index = None
    model = None
    try:
        import faiss  # type: ignore

        index_path = ARTIFACTS / "anime_bge_dec_26.index"
        if index_path.exists():
            index = faiss.read_index(str(index_path))
    except Exception as e:
        # raise CustomException(e,sys)
        index = None

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        # local-only load; if not cached this may fail in offline env
        model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    except Exception as e:
        # raise CustomException(e,sys)
        model = None
    return index, model


def load_artifacts() -> Artifacts:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    anime = pl.read_parquet(ARTIFACTS / "anime_data.parquet")
    top30 = pl.read_parquet(ARTIFACTS / "top30_for_10333_animes.parquet")
    train2969 = pl.read_parquet(ARTIFACTS / "animes_2969..parquet")
    holdout7359 = pl.read_parquet(ARTIFACTS / "animes_7359.parquet")
    booster = lgb.Booster(model_file=str(ARTIFACTS / "lgb_reranker_model.txt"))
    metadata = json.loads((ARTIFACTS / "reranker_metadata.json").read_text())
    feature_cols = list(metadata["feature_cols"])

    with open(ARTIFACTS / "id_mappings.pkl", "rb") as f:
        mappings = pickle.load(f)
    # mal_to_idx = {int(k): int(v) for k, v in mappings["mal_to_idx"].items()}
    # idx_to_mal = {int(k): int(v) for k, v in mappings["idx_to_mal"].items()}

    mal_to_idx = mappings["mal_to_idx"]
    idx_to_mal = mappings["idx_to_mal"]


    als_model = _safe_load_als()
    faiss_index, embed_model = _safe_load_faiss()

    # anime lookup
    keep_cols = [
        "mal_id", "title", "synopsis", "genres", "source", "genre_source",
        "popularity", "url", "image_url",
    ]
    anime_small = anime.select([c for c in keep_cols if c in anime.columns])
    anime_by_mal = {int(r["mal_id"]): r for r in anime_small.to_dicts()}

    # genre/source options (from catalog text fields)
    genres_set: set[str] = set()
    for gstr in anime["genres"].drop_nulls().to_list():
        for g in str(gstr).split(","):
            g = g.strip()
            if g:
                genres_set.add(g)
    genres = sorted(genres_set)
    sources = sorted([s for s in anime["source"].drop_nulls().unique().to_list() if str(s).strip()])

    seed_ids_2969 = set(int(x) for x in train2969["seed_anime_id"].unique().to_list())
    seed_ids_7359 = set(int(x) for x in holdout7359["seed_anime_id"].unique().to_list())
    all_seed_ids = set(int(x) for x in top30["seed_anime_id"].unique().to_list())

    _CACHE = Artifacts(
        anime=anime,
        top30=top30,
        train2969=train2969,
        holdout7359=holdout7359,
        booster=booster,
        metadata=metadata,
        feature_cols=feature_cols,
        mal_to_idx=mal_to_idx,
        idx_to_mal=idx_to_mal,
        als_model=als_model,
        faiss_index=faiss_index,
        embed_model=embed_model,
        anime_by_mal=anime_by_mal,
        genres=genres,
        sources=sources,
        seed_ids_2969=seed_ids_2969,
        seed_ids_7359=seed_ids_7359,
        all_seed_ids=all_seed_ids,
    )
    return _CACHE
