from __future__ import annotations

from typing import Any
import polars as pl
from .loader import Artifacts


def evaluation_payload(art: Artifacts) -> dict[str, Any]:
    meta = art.metadata
    # feature importance from booster (mapped to feature names by order)
    try:
        names = list(meta.get("feature_cols") or art.feature_cols)
        gains = art.booster.feature_importance(importance_type="gain")
        splits = art.booster.feature_importance(importance_type="split")
        # booster may store generic names; align by position
        fi = []
        for i, name in enumerate(names):
            fi.append({
                "feature": name,
                "importance_gain": float(gains[i]) if i < len(gains) else 0.0,
                "importance_split": int(splits[i]) if i < len(splits) else 0,
            })
        fi.sort(key=lambda x: x["importance_gain"], reverse=True)
    except Exception:
        fi = []

    # artifact-backed dataset stats
    total_candidates = art.top30.height
    total_seeds = art.top30["seed_anime_id"].n_unique()
    label_counts = {}
    try:
        vc = art.top30.group_by("label").len().sort("label")
        label_counts = {str(row["label"]): int(row["len"]) for row in vc.to_dicts()}
    except Exception:
        pass

    score_stats = {}
    for col in ["rerank_score"] if False else ["weighted_score", "als_score", "metadata_encoding_score", "embedding_score", "genre_jaccard"]:
        try:
            s = art.top30[col]
            score_stats[col] = {
                "min": round(float(s.min()), 4),
                "mean": round(float(s.mean()), 4),
                "max": round(float(s.max()), 4),
            }
        except Exception:
            pass

    # offline evaluation from notebooks (static, artifact/notebook-grounded)
    baseline_models = [
        {"model": "Text Embedding (BGE + cosine)", "queries": 419, "total_k": 31696, "total_hits": 3472, "mean_precision_at_k": 0.1037, "mean_ndcg_at_k": 0.1134, "mean_mrr_at_k": 0.3217, "mean_map_at_k": 0.0234, "catalog_coverage": 0.4570},
        {"model": "Metadata Encoding (genre/source cosine)", "queries": 419, "total_k": 31696, "total_hits": 3485, "mean_precision_at_k": 0.1046, "mean_ndcg_at_k": 0.1330, "mean_mrr_at_k": 0.5232, "mean_map_at_k": 0.0357, "catalog_coverage": 0.6443},
        {"model": "ALS Collaborative Filtering", "queries": 419, "total_k": 31696, "total_hits": 4176, "mean_precision_at_k": 0.1255, "mean_ndcg_at_k": 0.1619, "mean_mrr_at_k": 0.4779, "mean_map_at_k": 0.0549, "catalog_coverage": 0.6228},
        {"model": "Blended (RRF merge)", "queries": 419, "total_k": 31696, "total_hits": 5325, "mean_precision_at_k": 0.1571, "mean_ndcg_at_k": 0.1915, "mean_mrr_at_k": 0.4892, "mean_map_at_k": 0.0669, "catalog_coverage": 0.6568},
    ]

    return {
        "reranker": {
            "model": "LightGBM LambdaRank reranker",
            "validation_metrics": meta.get("validation_metrics", {}),
            "training_rows": meta.get("training_rows"),
            "training_groups": meta.get("training_groups"),
            "group_col": meta.get("group_col"),
            "target_col": meta.get("target_col"),
            "feature_cols": names,
            "hyperparameters": meta.get("hyperparameters", {}),
            "split": {"train_rows": 71250, "train_seeds": 2375, "val_rows": 17820, "val_seeds": 594, "note": "Group-aware split by seed_anime_id (no seed leakage)."},
        },
        "feature_importance": fi,
        "candidate_dataset": {
            "total_candidate_rows": total_candidates,
            "total_seeds": total_seeds,
            "train_pool_seeds": art.train2969["seed_anime_id"].n_unique(),
            "holdout_pool_seeds": art.holdout7359["seed_anime_id"].n_unique(),
            "label_counts": label_counts,
            "score_stats": score_stats,
        },
        "baseline_model_evaluation": baseline_models,
        "metric_definitions": {
            "NDCG@k": "Normalized Discounted Cumulative Gain: rewards relevant items ranked higher (position-aware), normalized to [0,1].",
            "Precision@k": "Fraction of top-k recommendations that are relevant (hits / k).",
            "Recall@k (Hit Rate)": "Fraction of all relevant items retrieved in top-k (hits / total_relevant).",
            "MRR@k": "Mean Reciprocal Rank of the first relevant item; emphasizes top-1 hit quality.",
            "MAP@k": "Mean of precision at each rank where a relevant item occurs; balances precision and recall across ranks.",
            "Catalog coverage": "Share of catalog items that appear in any recommendation list (diversity/exposure).",
        },
        "notes": [
            "Reranker metrics (NDCG@5/10) come from reranker_metadata.json / LightGBM training notebook.",
            "Baseline table comes from models_evaluations.ipynb (419 queries, per-query k = ground-truth size).",
            "ALS was evaluated after ID-mapping fix (index->mal_id) as noted in the notebook.",
        ],
    }
