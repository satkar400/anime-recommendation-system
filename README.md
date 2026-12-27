# Anime Recommendation System

Hybrid anime recommender with a FastAPI inference layer and a vanilla-JS frontend.  
Recommendations are produced from precomputed candidate signals (ALS / embedding / metadata / popularity) and ranked by a **LightGBM LambdaRank reranker**.

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ Browser (static frontend)                                                   │
│  static/index.html + css/styles.css + js/app.js                             │
│  - Home/onboarding + Skip (region/random fallback)                          │
│  - Catalog search/filter + anime detail                                     │
│  - Reranked recommendations + model scores + explanations + metrics panel   │
│  - Watched/rated history (localStorage) + personalized recs                 │
│  - Evaluation dashboard                                                      │
│  - Bottom chatbot widget (scoped)                                           │
└───────────────┬─────────────────────────────────────────────────────────────┘
                │ HTTP JSON (/api/*) + static files
┌───────────────▼─────────────────────────────────────────────────────────────┐
│ FastAPI app (src/app.py, main.py)                                           │
│  - serves frontend (/) and /static                                          │
│  - REST endpoints for home/catalog/detail/recs/session/eval/chat            │
│  - in-memory session store (SESSIONS) + client localStorage session state   │
└───────────────┬─────────────────────────────────────────────────────────────┘
                │ calls
┌───────────────▼─────────────────────────────────────────────────────────────┐
│ Recsys modules (src/recsys/)                                                │
│  loader.py      -> load/cache artifacts, indexes, optional ALS/FAISS        │
│  recommender.py -> seed recs, watched personalization, scoring, explanations│
│  metrics.py     -> batch metrics + evaluation payload                       │
│  chatbot.py     -> scoped intent routing + grounded local answers           │
└───────────────┬─────────────────────────────────────────────────────────────┘
                │ reads
┌───────────────▼─────────────────────────────────────────────────────────────┐
│ artifacts/                                                                  │
│  anime_data.parquet                  catalog metadata (10,328 anime)        │
│  top30_for_10333_animes.parquet      candidate+feature table (all seeds)    │
│  animes_2969..parquet                in-train seed candidate pool           │
│  animes_7359.parquet                 holdout seed candidate pool            │
│  embedding_recommendations.parquet   embedding candidates (reference)        │
│  lgb_reranker_model.txt              LightGBM LambdaRank booster            │
│  reranker_metadata.json              feature order + val metrics + hparams  │
│  id_mappings.pkl                     mal_id <-> idx mapping                 │
│  als_model_dec_26.pkl                ALS model (optional runtime load)      │
│  anime_bge_dec_26.index              FAISS BGE index (optional runtime load) │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Data / Artifact Contracts

| Artifact | Used for | Key fields |
|---|---|---|
| `anime_data.parquet` | Catalog/detail/search/cards | `mal_id,title,synopsis,genres,source,genre_source,popularity,url,image_url` (+ genre/source one-hot columns) |
| `top30_for_10333_animes.parquet` | Default candidate pool (all seeds) | `seed_anime_id,candidate_anime_id,genre_jaccard,shared_genre_count,seed_pop,cand_pop,pop_diff,label,weighted_score,als_score,metadata_encoding_score,embedding_score` |
| `animes_2969..parquet` | Candidate pool for in-train seeds (notebook routing) | same schema as above |
| `animes_7359.parquet` | Candidate pool for holdout seeds (notebook routing) | same schema as above |
| `lgb_reranker_model.txt` | Final ranking score | LightGBM booster (131 trees) |
| `reranker_metadata.json` | Inference feature order + eval metadata | `feature_cols`, `validation_metrics` (NDCG@5/10), `training_rows/groups`, `hyperparameters` |
| `id_mappings.pkl` | ALS/embedding id alignment | `mal_to_idx`, `idx_to_mal` (10,328 contiguous ids) |
| `als_model_dec_26.pkl` | Optional watched-user ALS personalization | pickled `implicit` ALS model (`model.item_factors/user_factors`) |
| `anime_bge_dec_26.index` | Optional semantic chatbot retrieval | FAISS FlatIP index (10,328 x 768, BGE-base) |

Reranker feature order (must match inference):  
`genre_jaccard, shared_genre_count, seed_pop, cand_pop, pop_diff, weighted_score, als_score, metadata_encoding_score, embedding_score`.

## Detailed Data & Function Flow

### 1. Startup / Artifact Loading
1. `main.py` runs `uvicorn src.app:app`.
2. FastAPI lifespan calls `load_artifacts()` (`src/recsys/loader.py`).
3. `load_artifacts()` loads and caches a singleton `Artifacts` object:
   - reads parquet files via Polars (`anime_data`, top30, 2969, 7359),
   - loads LightGBM booster + `reranker_metadata.json`,
   - loads `id_mappings.pkl`,
   - builds indexes: `anime_by_mal` (mal_id -> card/detail dict), genre/source option lists, seed-id sets (`2969/7359/all`),
   - lazily loads ALS pickle and FAISS index/embedder (`get_als_model`, `get_semantic_assets`) when their env flags are enabled, with graceful fallback to `None`.
4. All API handlers call `load_artifacts()` and reuse the cached object.

### 2. Home / Cold-Start Flow
Frontend (`static/js/app.js`):
1. `initHome()` calls `GET /api/health` for catalog/seed stats and `GET /api/home?limit=40`.
2. UI renders onboarding form (genre chips, mood, source, optional seed anime picker) and popular starter grid.
3. User actions:
   - **Get my recommendations**: collects selected genres/mood/source (+ optional seed pick) -> `GET /api/home?seed_genres=...&seed_mood=...&seed_source=...`.
   - **Skip**: browser tries `navigator.geolocation`; on success/failure falls back to locale/timezone region (`getRegionFromLocale()` / rough coord box) -> `GET /api/home?skip=true&region=...`.

Backend (`GET /api/home` in `src/app.py`):
1. Builds onboarding options from catalog (`genres/sources/moods`).
2. Selection priority:
   - if genres/mood/source provided: filter catalog by genre/source, sort by popularity => `mode=personalized`;
   - else if `skip=true` and region known: `_region_popular()` applies region->genre proxy then popularity sort => `mode=regional_popularity` (labeled as proxy);
   - else if `skip=true` and no region: random 40 from catalog => `mode=random_fallback`;
   - else default: global popularity.
3. Always includes `random_fallback` (random 40) for client-side resilience.
4. Returns `{mode,label,items,random_fallback,onboarding_options,notes}`.

### 3. Catalog Search & Anime Detail
- `GET /api/anime?q=&genre=&source=&sort=&limit=&offset=` filters/sorts `anime_data` and returns card rows (truncated synopsis).
- Frontend search box debounces input, shows dropdown results; Enter applies grid filter; clicking a result opens detail.
- `GET /api/anime/{mal_id}` returns full catalog row for the detail hero (image, synopsis, genres/source, popularity, MAL URL/ID).
- `openAnime(malId)` stores the selected anime in state, pushes it into local history (`localStorage`) and syncs session to backend.

### 4. Recommendation Flow (Core Reranker)
Endpoint: `GET /api/recommendations/{mal_id}?top_n=`

`recommend_for_seed()` (`src/recsys/recommender.py`):
1. Resolves seed card from `anime_by_mal`.
2. Selects candidate pool via `Artifacts.get_candidates(seed_mal_id)`:
   - seed in `2969` train pool -> `animes_2969..parquet` rows for seed
   - seed in `7359` holdout pool -> `animes_7359.parquet` rows for seed
   - else fallback -> `top30_for_10333_animes.parquet` rows for seed
3. Builds feature matrix in exact metadata order: `cand_df.select(feature_cols).to_numpy()`.
4. Scores candidates with LightGBM: `booster.predict(X)` -> `rerank_score`.
5. Sorts by `rerank_score` (desc), then `weighted_score`; returns top N.
6. For each recommendation, returns:
   - anime card metadata (title/image/synopsis/genres/url/id),
   - `model_scores`: `reranker_score`, `weighted_score`, `als_score`, `metadata_encoding_score`, `embedding_score`, `genre_jaccard`, `shared_genre_count`,
   - `why` feature values (genre overlap, popularity context),
   - `explanation` text from `explain_recommendation()` (genre overlap + strongest model signals + popularity relation + reranker score).
7. Computes batch metrics via `compute_batch_metrics()`:
   - avg genre Jaccard vs seed,
   - avg shared genres vs seed,
   - avg pairwise genre Jaccard within list / diversity (`1 - avg_pairwise_jaccard`),
   - reranker score mean and spread,
   - novelty proxy from popularity rank.
8. Frontend renders score pills, explanations, and the metrics panel.

### 5. Session, History, Watched Scores, Personalization
Frontend state (persisted in localStorage):
- `anirec_session_id`, `anirec_watched` (`[{mal_id,title,image_url,score}]`), `anirec_history`, `anirec_clicks`, `anirec_searches`.

Flow:
1. User opens anime -> added to visited history/clicks.
2. User sets score (1-10) and clicks "Mark watched" -> watched entry upserted locally.
3. Frontend syncs session to backend (`POST /api/recommendations/session`).
4. "My List" / Refresh personal recs calls `POST /api/recommendations/session` with watched scores.

Backend personalization (`recommend_for_watched()`):
1. Validates watched items and computes confidence: `confidence = 0` if score <= 4 else `1 + alpha*(score-4)` (alpha=1).
2. For each watched seed, gets reranker-ranked candidates (`recommend_for_seed`, top 30) and aggregates into a candidate map:
   - excludes already-watched ids,
   - adds `confidence * rerank_score` to personalized score,
   - tracks support count and keeps best explanation/score payload.
3. Optional ALS blend (`_als_recommend_for_watched()`): if ALS model + scipy/implicit runtime available, builds a user CSR vector from confident watched items (using `mal_to_idx`), calls `model.recommend(..., recalculate_user=True, filter_already_liked_items=True)`, maps item idx -> mal_id via `idx_to_mal`, and adds a small ALS score blend.
4. Ranks aggregated candidates, returns personalized list + batch metrics; also stores session payload in in-memory `SESSIONS`.
5. Frontend renders personalized recs and metrics.

### 6. Evaluation Metrics
Endpoint: `GET /api/evaluation` (`src/recsys/metrics.py`).
- Reads reranker metadata (`val_ndcg@5/10`, best iteration, training rows/groups, hyperparameters, feature list).
- Extracts LightGBM feature importance (gain/split) mapped by feature order.
- Computes artifact-backed dataset stats (candidate rows/seeds, label counts, score min/mean/max).
- Returns notebook-recorded baseline comparison table (Text Embedding, Metadata Encoding, ALS, Blended RRF; 419 queries) and metric definitions.
- Frontend renders cards/tables/bars/definitions.

### 7. Chatbot (Scoped Domain)
Endpoint: `POST /api/chat` (`src/recsys/chatbot.py`).
1. `detect_scope()` classifies message into `anime | model | site | mixed | out_of_scope` by keyword/intent rules.
2. Out-of-scope -> polite refusal (only anime / models-metrics / how-to-use site).
3. In-scope response assembly:
   - **site**: explains onboarding/skip, search/detail, scores/explanations, watched scoring, evaluation, theme toggle.
   - **model/metrics**: reports reranker NDCG@5/10, features, top gain features, baseline eval summary; points to Evaluation page.
   - **anime**: finds title matches in catalog (`_find_anime_by_text`); if found, returns synopsis snippet and top reranked similar picks via `recommend_for_seed`; else tries optional FAISS semantic search (`_semantic_search`, only when index+encoder available); else gives catalog guidance.
4. Returns `{scope, answer, cited}`; frontend displays scope tag and message.

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health + artifact/load status |
| GET | `/api/home` | Onboarding options + cold-start/skip/region/random recommendations |
| GET | `/api/anime` | Catalog search/filter/sort/pagination |
| GET | `/api/anime/{mal_id}` | Anime detail |
| GET | `/api/recommendations/{mal_id}` | Reranked recommendations for a seed anime |
| POST | `/api/recommendations/session` | Save session + personalized recs from watched scores |
| GET | `/api/session/{session_id}` | Inspect in-memory session state |
| POST | `/api/session/import` | Import/merge watched ratings into session state |
| GET | `/api/evaluation` | Reranker/baseline evaluation metrics payload |
| POST | `/api/chat` | Scoped chatbot response |

## Frontend (UX)

- Bright accent palette (coral/magenta, cyan/teal, amber, violet) with dark/light toggle (`localStorage`, defaults to system preference, dark fallback).
- Responsive card grids, detail hero, score pills, loading skeletons, empty/error states.
- Session persistence in browser localStorage; backend session sync for watched/click/search state.

## Run

```bash
uv sync
uv run uvicorn src.app:app --reload --host 127.0.0.1 --port 8000
# or
python main.py
```

Open: `http://127.0.0.1:8000`

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `HF_REPO_ID` | unset | Hugging Face repo containing the artifacts (`owner/name`); required when local files are missing |
| `HF_REPO_TYPE` | `dataset` | Hugging Face repo type (`dataset` or `model`) |
| `HF_TOKEN` | unset | Access token; required only for private Hugging Face repos |
| `HF_REVISION` | unset | Optional repo revision/branch/tag |
| `HF_ARTIFACTS_SUBDIR` | unset | Optional subfolder inside the repo containing the artifact files |
| `AUTO_DOWNLOAD_ARTIFACTS` | `true` | Download missing required artifacts from Hugging Face on startup; `false` forces local-only mode |
| `ARTIFACTS_DIR` | `artifacts` (`/app/artifacts` in container) | Local destination directory for artifacts |
| `HOST` | `127.0.0.1` (`0.0.0.0` in container / on Render) | Uvicorn bind host |
| `PORT` | `8000` local (`10000` container default; injected by Render) | Uvicorn bind port |
| `LOG_LEVEL` | `INFO` | Python logging verbosity (`DEBUG`/`INFO`/`WARNING`/`ERROR`) |
| `LOG_TO_FILE` | `false` | Also write logs under `LOG_DIR` when `true` |
| `LOG_DIR` | `./logs` | Directory for optional file logs |
| `ENABLE_ALS` | `false` | Lazy-load and optionally download `als_model_dec_26.pkl` (~311 MB, needs `implicit`) |
| `ENABLE_FAISS` | `false` | Lazy-load/download `anime_bge_dec_26.index` (~31 MB) and BGE embedder for semantic chatbot search |
| `LOAD_EMBED_MODEL` | `false` | Lazy-load the sentence-transformer independently of `ENABLE_FAISS` |
| `EMBED_MODEL_NAME` | `BAAI/bge-base-en-v1.5` | Sentence-transformer model name |

Legacy aliases `LOAD_ALS_MODEL`, `LOAD_FAISS_INDEX`, and `ENABLE_SEMANTIC_SEARCH` are still accepted.

## Setup: Hugging Face Artifacts, GitHub, and Automatic Download

### 1. Upload artifacts to a Hugging Face repository

1. On Hugging Face, create a **Dataset** repo (default) or a **Model** repo. Note the repo ID in `owner/name` format.
2. Upload these 7 required files (~17 MB total) to the repo root, preserving exact filenames:
   - `anime_data.parquet`
   - `top30_for_10333_animes.parquet`
   - `animes_2969..parquet` (double dot is intentional)
   - `animes_7359.parquet`
   - `lgb_reranker_model.txt`
   - `reranker_metadata.json`
   - `id_mappings.pkl`
3. Optional heavy files `als_model_dec_26.pkl` (311 MB), `anime_bge_dec_26.index` (31 MB), and `embedding_recommendations.parquet` (11 MB) do not need to be uploaded unless you enable ALS/FAISS. If your files live in a subfolder, set `HF_ARTIFACTS_SUBDIR`; if the repo is private, create a read token and set `HF_TOKEN`.
4. Set `HF_REPO_ID` to your repo ID and `HF_REPO_TYPE` to `dataset` (or `model`).

Binary artifacts are excluded from Git via `.gitignore` (`artifacts/.gitkeep` and `artifacts/reranker_metadata.json` remain tracked).

### 2. Push the code to GitHub

```bash
git status
git add .
git commit -m "Update AniRec app"
git push origin <branch>
```

Only code, config, and docs are pushed; no `.parquet`, `.pkl`, `.index`, `.bin`, `.pt`, or `.onnx` binaries.

### 3. Clone and verify automatic artifact download

```bash
git clone <your-github-repo>
cd anime-recommendation-system
uv sync
export HF_REPO_ID=<your-username>/<your-repo>
export HF_REPO_TYPE=dataset
python main.py
```

On startup, `src/app.py` calls `load_artifacts()` in `src/recsys/loader.py`, which checks `ARTIFACTS_DIR` and downloads only missing required files via `huggingface_hub.hf_hub_download`. Existing local files are never re-downloaded. To fetch artifacts before starting the server:

```bash
python scripts/fetch_artifacts.py
```

Useful flags: `--artifacts-dir /path`, `--force` (redownload), `--include-optional` (fetch enabled optional files). Verify with `GET /api/health` → `{"ok": true, ...}` and log line `artifact_load_complete`. Set `AUTO_DOWNLOAD_ARTIFACTS=false` for fully offline/local-only operation; missing files then fail with an explicit error naming `ARTIFACTS_DIR` and `HF_REPO_ID`.

If `huggingface_hub` is missing, `HF_REPO_ID` is unset, `HF_TOKEN` is invalid, or the network fails, the app logs a clear error instead of crashing silently; optional model files or libraries failing to load are logged and degrade gracefully.

## Deploy to Render

`render.yaml` defines a single free-tier Docker Blueprint. Render injects `PORT` automatically, and the container CMD binds `0.0.0.0:${PORT:-10000}`.

### Docker Blueprint (recommended)

1. Push the repo to GitHub and connect Render to it.
2. In the Render Dashboard: **New + → Blueprint** → select the repo and `render.yaml`.
3. When prompted, set `HF_REPO_ID` to your Hugging Face repo ID; set `HF_TOKEN` if the repo is private (leave blank for public repos).
4. Deploy and open `/api/health`. On first boot (and after each ephemeral-disk restart), missing artifacts are downloaded into `/app/artifacts`.

Manual Docker setup (without Blueprint): **New + → Web Service → Docker**, Dockerfile `./Dockerfile`, Docker Context `.`, Health Check Path `/api/health`, and env vars from the table above.

### Native Python on Render

1. **New + → Web Service → Python** runtime, connected to the same GitHub repo.
2. Build Command: `pip install .`
3. Start Command: `python main.py` (or `uvicorn src.app:app --host 0.0.0.0 --port $PORT`)
4. Environment variables: `HF_REPO_ID`, `HF_REPO_TYPE`, `HF_TOKEN` (if private), `LOG_LEVEL=INFO`, `AUTO_DOWNLOAD_ARTIFACTS=true`, `ENABLE_ALS=false`, `ENABLE_FAISS=false`. Render sets `PORT` and `RENDER=true`; `main.py` defaults to `0.0.0.0:${PORT:-10000}` on Render.

### Free-tier and memory-saving notes

- Render Free: 512 MB RAM, 0.1 CPU, ephemeral filesystem, 15-minute idle spin-down. Core artifact loading uses roughly 188 MB RSS; downloading ~17 MB on cold start adds a few seconds.
- Leave `ENABLE_ALS=false` and `ENABLE_FAISS=false`: ALS (311 MB), FAISS (31 MB), and the BGE embedder can exceed the 512 MB limit.
- Keep `LOG_TO_FILE=false` on ephemeral filesystems and run a single worker (each worker loads its own artifact copy).
- `SESSIONS` is in-memory and resets on restart/scale; browser `localStorage` re-syncs via `/api/recommendations/session` on load, and ratings can be exported/imported as JSON.

## Local Docker

```bash
docker build -t anirec .
docker run --rm -p 10000:10000 \
  -e HF_REPO_ID=<your-username>/<your-repo> \
  -e HF_REPO_TYPE=dataset \
  anirec
```

Open `http://127.0.0.1:10000`. The image contains no artifacts; they download into `/app/artifacts` at startup. Override `PORT` for other hosts (e.g. `PORT=8080`).

## Notes / Assumptions

- `animes_2969..parquet` has a double-dot filename in artifacts; loader reads it as-is.
- No explicit region field exists in data. “Regional popular” uses browser locale/geolocation hint mapped to a small genre-popularity proxy and is labeled as approximate; if unavailable, Skip falls back to random 40.
- Core reranker recommendations work from parquet + LightGBM artifacts; ALS/FAISS/embedding paths are optional and guarded.
- Evaluation values shown are the recorded notebook/artifact results (not recomputed at request time).
- Chatbot is intentionally scoped: anime, model/metrics, and site usage only.
