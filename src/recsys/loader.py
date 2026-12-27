"""Artifact loading and Hugging Face synchronization for AniRec.

Core catalog/reranker artifacts are loaded eagerly from ARTIFACTS_DIR (needed by the API).
Missing required files are downloaded automatically from HF_REPO_ID when available.
Heavy/optional artifacts (ALS pickle, FAISS index, embedding model) are lazy-loaded and
gated by environment flags to keep startup memory low on constrained hosts.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import lightgbm as lgb
import polars as pl

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_ARTIFACTS = [
    "anime_data.parquet",
    "top30_for_10333_animes.parquet",
    "animes_2969..parquet",
    "animes_7359.parquet",
    "lgb_reranker_model.txt",
    "reranker_metadata.json",
    "id_mappings.pkl",
]

OPTIONAL_ARTIFACT_FLAGS = {
    "als_model_dec_26.pkl": ("ENABLE_ALS", "LOAD_ALS_MODEL"),
    "anime_bge_dec_26.index": ("ENABLE_FAISS", "LOAD_FAISS_INDEX", "ENABLE_SEMANTIC_SEARCH"),
}


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_any(*names: str, default: bool = False) -> bool:
    return any(_env_bool(name, default) for name in names)


def get_artifacts_dir() -> Path:
    """Return configured artifacts directory (defaults to repo ./artifacts)."""
    raw = os.getenv("ARTIFACTS_DIR", "artifacts")
    path = Path(raw)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


ARTIFACTS = get_artifacts_dir()


def _missing_required_files(artifacts_dir: Path) -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if not (artifacts_dir / name).exists()]


def sync_artifacts(
    artifacts_dir: Path | None = None,
    include_optional: bool = False,
    force: bool = False,
) -> list[str]:
    """Download missing artifacts from the configured Hugging Face repository."""
    target_dir = (artifacts_dir or get_artifacts_dir()).resolve()
    files: list[str] = []
    for name in REQUIRED_ARTIFACTS:
        if force or not (target_dir / name).exists():
            files.append(name)
    if include_optional:
        for name, flags in OPTIONAL_ARTIFACT_FLAGS.items():
            if _env_any(*flags) and (force or not (target_dir / name).exists()):
                files.append(name)
    if not files:
        logger.info("artifact_sync_skipped reason=all_present dir=%s", target_dir)
        return []

    repo_id = os.getenv("HF_REPO_ID", "").strip()
    if not repo_id:
        raise RuntimeError(
            f"Missing required artifacts in {target_dir}, and HF_REPO_ID is not set. "
            "Set HF_REPO_ID (plus HF_TOKEN for a private repo) to download automatically, "
            "or place the artifact files in ARTIFACTS_DIR."
        )

    repo_type = os.getenv("HF_REPO_TYPE", "dataset").strip().lower() or "dataset"
    if repo_type not in {"dataset", "model"}:
        raise RuntimeError(f"Unsupported HF_REPO_TYPE={repo_type!r}; expected 'dataset' or 'model'.")

    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download artifacts automatically; "
            "install it with 'pip install huggingface_hub' or 'uv sync'."
        ) from exc

    token = os.getenv("HF_TOKEN") or None
    revision = os.getenv("HF_REVISION", "").strip() or None
    subdir = os.getenv("HF_ARTIFACTS_SUBDIR", "").strip().strip("/")
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []

    for name in files:
        filename = f"{subdir}/{name}" if subdir else name
        kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "filename": filename,
            "local_dir": str(target_dir),
        }
        if token:
            kwargs["token"] = token
        if revision:
            kwargs["revision"] = revision
        try:
            source = Path(hf_hub_download(**kwargs))
            dest = target_dir / name
            if source.resolve() != dest.resolve():
                tmp = dest.with_name(dest.name + ".tmp")
                shutil.copyfile(source, tmp)
                os.replace(tmp, dest)
        except Exception as exc:
            logger.exception(
                "artifact_download_failed file=%s repo_id=%s repo_type=%s",
                name,
                repo_id,
                repo_type,
            )
            raise RuntimeError(
                f"Failed to download '{name}' from Hugging Face repo '{repo_id}' "
                f"(type={repo_type}). Check HF_REPO_ID, HF_REPO_TYPE, HF_TOKEN (if private), "
                f"and network access, or set AUTO_DOWNLOAD_ARTIFACTS=false with local files "
                f"in {target_dir}."
            ) from exc
        logger.info("artifact_downloaded file=%s repo_id=%s repo_type=%s", name, repo_id, repo_type)
        downloaded.append(name)
    return downloaded


def ensure_artifacts_present(artifacts_dir: Path | None = None) -> None:
    """Verify required local artifacts exist, downloading them automatically when missing."""
    target_dir = (artifacts_dir or get_artifacts_dir()).resolve()
    missing = _missing_required_files(target_dir)
    if missing and _env_bool("AUTO_DOWNLOAD_ARTIFACTS", True):
        logger.info("artifact_auto_download_start missing=%s dir=%s", missing, target_dir)
        sync_artifacts(target_dir)
        missing = _missing_required_files(target_dir)
    if missing:
        raise FileNotFoundError(
            f"Missing required artifacts: {missing} in {target_dir}. "
            "Set HF_REPO_ID (plus HF_TOKEN if private) to download automatically, "
            "or place the files in ARTIFACTS_DIR."
        )


def _ensure_optional_file(path: Path, name: str) -> None:
    if path.exists() or not _env_bool("AUTO_DOWNLOAD_ARTIFACTS", True):
        return
    try:
        sync_artifacts(path.parent, include_optional=True)
    except Exception:
        logger.warning("optional_artifact_download_skipped file=%s", name, exc_info=True)


@dataclass
class Artifacts:
    """Loaded artifacts and indexes used by recommendation endpoints."""

    anime: pl.DataFrame
    top30: pl.DataFrame
    train2969: pl.DataFrame
    holdout7359: pl.DataFrame
    booster: lgb.Booster
    metadata: dict[str, Any]
    feature_cols: list[str]
    mal_to_idx: dict[int, int]
    idx_to_mal: dict[int, int]
    anime_by_mal: dict[int, dict]
    genres: list[str]
    sources: list[str]
    artifacts_dir: Path
    seed_ids_2969: set[int] = field(default_factory=set)
    seed_ids_7359: set[int] = field(default_factory=set)
    all_seed_ids: set[int] = field(default_factory=set)
    als_model: Any | None = None
    faiss_index: Any | None = None
    embed_model: Any | None = None
    _als_loaded: bool = False
    _faiss_loaded: bool = False
    _embed_loaded: bool = False

    def get_candidates(self, seed_mal_id: int) -> pl.DataFrame:
        """Return the candidate pool for a seed, matching notebook routing."""
        if seed_mal_id in self.seed_ids_2969:
            return self.train2969.filter(pl.col("seed_anime_id") == seed_mal_id)
        if seed_mal_id in self.seed_ids_7359:
            return self.holdout7359.filter(pl.col("seed_anime_id") == seed_mal_id)
        return self.top30.filter(pl.col("seed_anime_id") == seed_mal_id)

    def get_als_model(self) -> Any | None:
        """Lazy-load ALS model when enabled and available."""
        if self._als_loaded:
            return self.als_model
        with _ALS_LOCK:
            if self._als_loaded:
                return self.als_model
            if not _env_any("ENABLE_ALS", "LOAD_ALS_MODEL"):
                logger.info("als_model_skipped reason=ENABLE_ALS_disabled")
                self._als_loaded = True
                return None
            path = self.artifacts_dir / "als_model_dec_26.pkl"
            _ensure_optional_file(path, "als_model_dec_26.pkl")
            self.als_model = _safe_load_als(path)
            self._als_loaded = True
            logger.info("als_model_loaded loaded=%s", self.als_model is not None)
            return self.als_model

    def get_semantic_assets(self) -> tuple[Any | None, Any | None]:
        """Lazy-load FAISS index / embedding model when enabled and available."""
        if self._faiss_loaded and self._embed_loaded:
            return self.faiss_index, self.embed_model
        with _FAISS_LOCK:
            if not self._faiss_loaded:
                if _env_any("ENABLE_FAISS", "LOAD_FAISS_INDEX", "ENABLE_SEMANTIC_SEARCH"):
                    path = self.artifacts_dir / "anime_bge_dec_26.index"
                    _ensure_optional_file(path, "anime_bge_dec_26.index")
                    self.faiss_index = _safe_load_faiss_index(path)
                    logger.info("faiss_index_loaded loaded=%s", self.faiss_index is not None)
                else:
                    logger.info("faiss_index_skipped reason=ENABLE_FAISS_disabled")
                self._faiss_loaded = True
            if not self._embed_loaded:
                if _env_any("LOAD_EMBED_MODEL", "ENABLE_FAISS", "ENABLE_SEMANTIC_SEARCH"):
                    self.embed_model = _safe_load_embed_model()
                    logger.info("embed_model_loaded loaded=%s", self.embed_model is not None)
                else:
                    logger.info("embed_model_skipped reason=LOAD_EMBED_MODEL_disabled")
                self._embed_loaded = True
        return self.faiss_index, self.embed_model


_CACHE: Artifacts | None = None
_CACHE_LOCK = Lock()
_ALS_LOCK = Lock()
_FAISS_LOCK = Lock()


def _safe_load_als(path: Path) -> Any | None:
    try:
        if not path.exists():
            logger.warning("als_model_missing path=%s", path)
            return None
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            return obj.get("model", obj)
        return obj
    except Exception:
        logger.exception("als_model_load_failed path=%s", path)
        return None


def _safe_load_faiss_index(path: Path) -> Any | None:
    try:
        if not path.exists():
            logger.warning("faiss_index_missing path=%s", path)
            return None
        import faiss  # type: ignore

        return faiss.read_index(str(path))
    except Exception:
        logger.exception("faiss_index_load_failed path=%s", path)
        return None


def _safe_load_embed_model() -> Any | None:
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model_name = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-base-en-v1.5")
        return SentenceTransformer(model_name)
    except Exception:
        logger.exception("embed_model_load_failed")
        return None


def load_artifacts(force_reload: bool = False) -> Artifacts:
    """Load and cache core artifacts; optional heavy assets remain lazy."""
    global _CACHE
    if _CACHE is not None and not force_reload:
        return _CACHE
    with _CACHE_LOCK:
        if _CACHE is not None and not force_reload:
            return _CACHE

        artifacts_dir = get_artifacts_dir()
        ensure_artifacts_present(artifacts_dir)
        logger.info("artifact_load_start dir=%s", artifacts_dir)

        anime = pl.read_parquet(artifacts_dir / "anime_data.parquet")
        top30 = pl.read_parquet(artifacts_dir / "top30_for_10333_animes.parquet")
        train2969 = pl.read_parquet(artifacts_dir / "animes_2969..parquet")
        holdout7359 = pl.read_parquet(artifacts_dir / "animes_7359.parquet")
        booster = lgb.Booster(model_file=str(artifacts_dir / "lgb_reranker_model.txt"))
        metadata = json.loads((artifacts_dir / "reranker_metadata.json").read_text())
        feature_cols = list(metadata["feature_cols"])

        with open(artifacts_dir / "id_mappings.pkl", "rb") as f:
            mappings = pickle.load(f)
        mal_to_idx = mappings["mal_to_idx"]
        idx_to_mal = mappings["idx_to_mal"]

        keep_cols = [
            "mal_id", "title", "synopsis", "genres", "source", "genre_source",
            "popularity", "url", "image_url",
        ]
        anime_small = anime.select([c for c in keep_cols if c in anime.columns])
        anime_by_mal = {int(r["mal_id"]): r for r in anime_small.to_dicts()}

        genres_set: set[str] = set()
        for gstr in anime["genres"].drop_nulls().to_list():
            for g in str(gstr).split(","):
                g = g.strip()
                if g:
                    genres_set.add(g)
        genres = sorted(genres_set)
        sources = sorted([s for s in anime["source"].drop_nulls().unique().to_list() if str(s).strip()])

        seed_ids_2969 = {int(x) for x in train2969["seed_anime_id"].unique().to_list()}
        seed_ids_7359 = {int(x) for x in holdout7359["seed_anime_id"].unique().to_list()}
        all_seed_ids = {int(x) for x in top30["seed_anime_id"].unique().to_list()}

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
            anime_by_mal=anime_by_mal,
            genres=genres,
            sources=sources,
            artifacts_dir=artifacts_dir,
            seed_ids_2969=seed_ids_2969,
            seed_ids_7359=seed_ids_7359,
            all_seed_ids=all_seed_ids,
        )
        logger.info(
            "artifact_load_complete catalog=%s seeds=%s als_lazy=%s faiss_lazy=%s",
            anime.height,
            len(all_seed_ids),
            _env_any("ENABLE_ALS", "LOAD_ALS_MODEL"),
            _env_any("ENABLE_FAISS", "LOAD_FAISS_INDEX", "ENABLE_SEMANTIC_SEARCH"),
        )
        return _CACHE
