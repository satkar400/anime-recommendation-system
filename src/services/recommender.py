"""Recommender service: loads ML artifacts once and serves optimized queries."""

import numpy as np
import polars as pl
import cProfile
import pstats
from io import StringIO

from src.config.config import data_config
from src.utils.logging import logger


class RecommenderService:
    """In-memory recommendation engine backed by precomputed artifacts."""

    def __init__(self, cfg: data_config | None = None):
        self.cfg = cfg or data_config()
        self.cfg.validate()

        logger.info("Loading dataframe...")
        self.df = pl.read_csv(self.cfg.dataframe)

        logger.info("Loading similarity matrix (converting to numpy)...")
        self.sim = np.asarray(joblib_load(self.cfg.similarity_matrix), dtype=np.float32)

        logger.info("Loading ALS model...")
        self.als_model = joblib_load(self.cfg.als_model)
        self.item_factors = np.asarray(self.als_model.item_factors, dtype=np.float32)

        logger.info("Loading LightGBM ranking model...")
        self.ranking_model = joblib_load(self.cfg.ranking_model)

        logger.info("Loading image url map...")
        self.image_by_mal = self._load_image_map()

        self._build_indexes()
        self._precompute_base_scores()

        logger.info("Recommender service ready (%d animes, %d factors)",
                    self.n_items, self.item_factors.shape[1])

    # ------------------------------------------------------------------ init
    def _load_image_map(self) -> dict[int, str]:
        """mal_id -> poster url (latest wins on duplicates)."""
        img = pl.read_csv(self.cfg.image_urls)
        return {int(r["mal_id"]): str(r["image_url"]) for r in img.iter_rows(named=True)}

    def _build_indexes(self) -> None:
        self.mal_ids = self.df["mal_id"].to_numpy()            # (N,) int64
        self.indices = self.df["index"].to_numpy()             # (N,) aligned row ids
        self.titles = self.df["title"].to_list()
        self.urls = self.df["url"].to_list()

        # mal_id -> row index (into sim / arrays)
        self.by_mal = {int(m): int(i) for m, i in zip(self.mal_ids, self.indices)}

        # title -> mal_id (exact + case-insensitive)
        self.title_to_mal = {t: int(m) for t, m in zip(self.titles, self.mal_ids)}
        self.title_lower_to_mal = {t.lower(): int(m) for t, m in zip(self.titles, self.mal_ids)}

        # mal_id -> full row dict (avoids per-request dataframe filters)
        self.rows = {r["mal_id"]: r for r in self.df.iter_rows(named=True)}

        # search index sorted by popularity (lower = more popular)
        pops = self.df["popularity"].to_numpy()
        order = np.argsort(pops)
        self.search_index = [
            (self.titles[i].lower(), self.titles[i], int(self.mal_ids[i]), int(pops[i]))
            for i in order
        ]

        self.n_items = int(self.df.height)

    def _precompute_base_scores(self) -> None:
        """Static per-item score from the LightGBM ranker (user-agnostic prior)."""
        X = np.column_stack(
            [np.full(len(self.mal_ids), self.cfg.default_user, dtype=np.int64), self.mal_ids]
        )
        preds = self.ranking_model.predict(X)
        self.base_scores = self._minmax(preds)

        # normalized array indexed by mal_id (row 0 = padding), for candidate ranking
        self.base_by_mal_norm = np.full(int(self.item_factors.shape[0]), 0.0)
        self.base_by_mal_norm[self.mal_ids] = self.base_scores

        # popularity prior: lower popularity number -> higher score
        pops = self.df["popularity"].to_numpy().astype(np.float64)
        self.popularity_prior = self._minmax(-np.log(pops + 1e-6))

    @staticmethod
    def _minmax(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi - lo < 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    # ------------------------------------------------------------- utilities
    def resolve_title(self, title: str) -> int | None:
        """Exact, then case-insensitive title lookup."""
        mal_id = self.title_to_mal.get(title)
        if mal_id is None:
            mal_id = self.title_lower_to_mal.get(title.strip().lower())
        return mal_id

    def search(self, query: str, limit: int = 10) -> list[dict]:
        q = query.strip().lower()
        if not q:
            return []
        exact, prefix, contains = [], [], []
        for low, title, mal_id, pop in self.search_index:
            if low == q:
                exact.append((mal_id, title, pop))
            elif low.startswith(q):
                prefix.append((mal_id, title, pop))
            elif q in low:
                contains.append((mal_id, title, pop))
        results = exact + prefix + contains
        return [
            {
                "mal_id": m,
                "title": t,
                "popularity": p,
                "url": self.urls[self.by_mal[m]],
                "image_url": self.image_by_mal.get(m, ""),
            }
            for m, t, p in results[:limit]
        ]

    def get_anime(self, mal_id: int) -> dict | None:
        row = self.rows.get(int(mal_id))
        if row is None:
            return None
        return {
            "mal_id": row["mal_id"],
            "title": row["title"],
            "genres": [g.strip() for g in row["genres"].split(",") if g.strip()],
            "synopsis": row["synopsis"],
            "popularity": row["popularity"],
            "url": row["url"],
            "image_url": self.image_by_mal.get(row["mal_id"], ""),
        }

    def related(self, mal_id: int, n: int = 10) -> list[dict]:
        """Content-based recommendations used on the anime landing page."""
        idx = self.by_mal.get(int(mal_id))
        if idx is None:
            return []
        order = np.argsort(-self.sim[idx])
        out = []
        for j in order:
            if int(j) == idx:
                continue
            m = int(self.mal_ids[j])
            row = self.rows[m]
            out.append({
                "mal_id": m,
                "title": row["title"],
                "popularity": row["popularity"],
                "url": row["url"],
                "image_url": self.image_by_mal.get(m, ""),
            })
            if len(out) >= n:
                break
        return out

    # ------------------------------------------------------ title-based (legacy)
    def recommend_for_title(self, title: str, n: int = 20) -> list[dict]:
        """Reproduces the original /recommend flow, fully vectorized."""
        mal_id = self.resolve_title(title)
        if mal_id is None:
            return []
        idx = self.by_mal[mal_id]

        # content candidates: top-100 similar by embedding cosine
        row = self.sim[idx]
        order = np.argsort(-row)[1:101]
        content_ids = self.mal_ids[order]
        content_scores = row[order].astype(np.float64)

        # collab candidates: ALS similar items
        sim_ids, sim_scores = self.als_model.similar_items(int(mal_id), N=101)
        collab_ids = np.asarray(sim_ids[1:], dtype=np.int64)
        collab_scores = np.asarray(sim_scores[1:], dtype=np.float64)

        candidates = self._merge_candidates(content_ids, content_scores,
                                            collab_ids, collab_scores)
        return self._rank_candidates(candidates, n)

    # ------------------------------------------------------- personalized path
    def recommend_for_profile(self, profile, n: int = 20) -> list[dict]:
        """Blend base prior + personalized content + personalized collab."""
        base = self.base_scores
        if profile.empty:
            scores = 0.6 * base + 0.4 * self.popularity_prior
        else:
            collab = self.item_factors @ profile.user_vec            # (n_items_total,)
            collab = collab[self.mal_ids]
            collab = self._minmax(collab)

            content = profile.content_vec / max(profile.content_weight, 1e-6)
            content = self._minmax(content)

            scores = (
                self.cfg.base_weight * base
                + self.cfg.content_weight * content
                + self.cfg.collab_weight * collab
                + 0.1 * self.popularity_prior
            )

        order = np.argsort(-scores)[:n]
        rated = list(profile.rated)
        results = []
        for j in order:
            m = int(self.mal_ids[j])
            if m in profile.rated:
                continue
            row = self.rows[m]
            reason = None
            if rated:
                reason = self._best_rated_match(idx=int(j), rated=rated)
            results.append({
                "mal_id": m,
                "title": row["title"],
                "genres": [g.strip() for g in row["genres"].split(",") if g.strip()],
                "synopsis": row["synopsis"],
                "popularity": row["popularity"],
                "url": row["url"],
                "image_url": self.image_by_mal.get(m, ""),
                "score": float(scores[j]),
                "reason": reason,
            })
            if len(results) >= n:
                break
        return results

    def _best_rated_match(self, idx: int, rated: list[int]) -> str | None:
        """Title of the user's rated anime most similar to candidate `idx`."""
        best, best_sim = None, -1.0
        for m in rated:
            ridx = self.by_mal.get(m)
            if ridx is None:
                continue
            s = float(self.sim[idx, ridx])
            if s > best_sim:
                best_sim, best = s, m
        return self.rows[best]["title"] if best is not None else None

    # ------------------------------------------------------------ candidates
    def _merge_candidates(self, content_ids, content_scores, collab_ids, collab_scores):
        score_map = {}
        for m, s in zip(content_ids, content_scores):
            score_map[int(m)] = score_map.get(int(m), 0.0) + float(s)
        for m, s in zip(collab_ids, collab_scores):
            score_map[int(m)] = score_map.get(int(m), 0.0) + float(s)
        return score_map

    def _rank_candidates(self, score_map: dict, n: int) -> list[dict]:
        mal_ids = np.array(list(score_map.keys()), dtype=np.int64)
        total = np.array([score_map[m] for m in mal_ids], dtype=np.float64)

        # ranking model prior for each candidate (precomputed at startup)
        base = self.base_by_mal_norm[mal_ids]
        scores = self._minmax(total) + 0.6 * base
        order = np.argsort(-scores)

        out = []
        for j in order:
            m = int(mal_ids[j])
            row = self.rows[m]
            out.append({
                "mal_id": m,
                "title": row["title"],
                "genres": [g.strip() for g in row["genres"].split(",") if g.strip()],
                "synopsis": row["synopsis"],
                "popularity": row["popularity"],
                "url": row["url"],
                "image_url": self.image_by_mal.get(m, ""),
                "score": float(scores[j]),
            })
            if len(out) >= n:
                break
        return out


def joblib_load(path):
    import joblib
    with open(path, "rb") as f:
        return joblib.load(f)

def main() -> None:
    RecommenderService()

if __name__ == "__main__":
    # Run the profiler
    profiler = cProfile.Profile()
    profiler.enable()
    main()
    profiler.disable()

    # Process stats
    stats = pstats.Stats(profiler)
    stats.strip_dirs()       # Remove directory paths for clean reading
    stats.sort_stats('cumtime') # Sort by total time spent in function & subfunctions

    # Filter and print only useful application calls (excluding python built-ins/site-packages)
    # Adjust the restriction string (e.g., your module name or filename) as needed
    print("--- Top Bottlenecks Requiring Work ---")
    stats.print_stats(50)    # Shows top 10 most expensive calls
