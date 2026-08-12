# Anime Recommendation System

Real-time personalized anime recommendations (ALS + content similarity + LightGBM)
with a minimal vanilla-JS frontend: survey-based cold start with CSV import/export,
interaction tracking, and an anime-only chatbot (Groq / Grok / OpenAI).

<div align="center">
  <video src="https://github.com/user-attachments/assets/2eac225c-4144-4fbf-90a7-80e9de3a73b7" width="400" controls></video>
</div>


> The FastAPI backend serves the vanilla-JS frontend from the same origin, so
> cookies and `/api/*` calls need no proxy or CORS configuration.

## Project layout

```
├── main.py                    # FastAPI app: routes, CORS, session cookies, static mount
├── src/
│   ├── config/config.py       # paths (repo-relative), blend weights, artifact validation
│   ├── services/
│   │   ├── recommender.py     # single engine: loads artifacts once, prebuilt maps,
│   │   │                      # vectorized scoring, personalized blending
│   │   └── chat.py            # LLM tool-calling chatbot (grok/openai) + rule fallback
│   ├── session.py             # in-memory per-session profiles, incremental feedback, reset
│   └── utils/                 # logging + custom exceptions
├── static/                    # dependency-free SPA (hash router, no build step)
│   ├── index.html
│   ├── css/style.css
│   └── js/  (config, api, app, views/{home,survey,anime}, components/{search,chat})
├── artifacts/                 # ML artifacts (tracked via git-lfs)
├── Dockerfile                 # runtime image (Python 3.11, CPU-only torch)
├── requirements.txt           # pinned runtime deps for the Docker image
├── .gitattributes             # git-lfs config for artifacts/*
└── smoke_test.py              # end-to-end API verification
```

## Run locally

```bash
uv sync            # install deps from pyproject.toml
uv run uvicorn main:app --reload
```

Open http://127.0.0.1:8000 — Swagger/OpenAPI docs at `/docs`.

## Chatbot (Groq / Grok / OpenAI)

Copy `.env.example` to `.env` and set a key:

```bash
# Groq (also hosts Grok + Llama models) — keys start with "gsk_"
CHAT_PROVIDER=groq
GROQ_API_KEY=gsk-...

# or OpenAI
# CHAT_PROVIDER=openai
# LLM_API_KEY=sk-...

# or Grok / xAI — keys start with "xai-"
# CHAT_PROVIDER=grok
# GROK_API_KEY=xai-...
```

Optional overrides: `LLM_BASE_URL`, `LLM_MODEL`. The chat bar **only answers
anime/manga questions** and politely declines anything else. Without a key it
falls back to a rule-based responder (`recommend similar to X`, `rate X 8`,
`what's popular`).

## Survey

- Add watched anime + score 1–10 (or **Skip**).
- The list persists server-side — editing the survey again restores your ratings.
- **Export CSV** / **Import CSV** (`mal_id,title,score`) for easy backup/transfer.
- **Reset** clears your survey and recommendation history (`POST /api/reset`).

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET  | `/` | SPA frontend |
| GET  | `/api/health` | status + session count |
| GET  | `/api/search?q=&limit=` | title autocomplete |
| GET  | `/api/anime/{mal_id}` | anime info + 10 related; records `anime_view` |
| POST | `/api/survey` | `{items:[{mal_id\|title, score}]}` → builds profile + 15 recs |
| GET  | `/api/recommendations?limit=` | personalized feed (20 on the landing page) |
| POST | `/api/recommend` | legacy title-based recs |
| POST | `/api/events` | record implicit feedback (`anime_view`, `anime_click`, …) |
| GET  | `/api/profile` | session profile state (includes rated titles) |
| POST | `/api/reset` | clear the session's survey + interaction history |
| POST | `/api/chat` | chatbot (Grok/OpenAI or rule-based) |

Profiles are anonymous, cookie-keyed, and held **in-memory** (reset on restart).

## Deploying on Oracle Cloud

The whole app (frontend + API) runs in one Docker container on an OCI Compute
instance. The ~400 MB ML artifacts live in `artifacts/` and are stored with
**git-lfs**, so a normal `git clone` pulls everything you need.

### 1. Provision the VM

- Create a Compute instance (e.g. **Ubuntu 24.04**). Pick an **x86_64** shape
  (Intel/AMD — e.g. `VM.Standard.E4.Flex`, `VM.Standard.E5.Flex`); the CPU wheels
  for `polars-lts-cpu`, `implicit` and `lightgbm` are x86_64 only, so **avoid the
  Ampere ARM shapes**.
- Pick at least **8 GB RAM** (the 298 MB similarity matrix plus the models load
  into RAM; 4 GB is tight).
- SSH in with your key.

### 2. Open port 8000

- **OCI security list**: in the VCN → Security Lists → your list → Add Ingress
  Rule: Source CIDR `0.0.0.0/0`, IP protocol **TCP**, destination port **8000**.
- **VM firewall** (Ubuntu):
  ```bash
  sudo ufw allow 8000/tcp
  ```

### 3. Install Docker and git-lfs on the VM

```bash
sudo apt update
sudo apt install -y docker.io git git-lfs
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
```
Log out and back in so `docker` works without `sudo`.

### 4. Clone the repo and pull the artifacts

```bash
git clone <your-repo-url> rec-sys
cd rec-sys
git lfs install
git lfs pull        # downloads artifacts/* (~400 MB)
```

### 5. Configure the environment

```bash
cp .env.example .env
nano .env           # set CHAT_PROVIDER and GROQ_API_KEY
```

### 6. Build and run

```bash
docker build -t anime-recsys .
docker run -d --name anime-recsys \
  -p 8000:8000 \
  --env-file .env \
  --restart unless-stopped \
  anime-recsys
```

Model loading takes ~1–2 minutes on first start.

### 7. Verify

```bash
curl http://localhost:8000/api/health
# {"status":"ok","sessions":0}
```

Open `http://<VM-public-IP>:8000`.

### 8. Deploy an update

```bash
git pull && git lfs pull
docker build -t anime-recsys .
docker rm -f anime-recsys
docker run -d --name anime-recsys -p 8000:8000 --env-file .env \
  --restart unless-stopped anime-recsys
```

## Notes

- `artifacts/` is tracked with **git-lfs** — run `git lfs install && git lfs pull`
  on any machine that clones the repo.
- The image deliberately installs **CPU-only torch** (the similarity-matrix pickle
  stores torch tensors); the CPU index keeps the image ~2 GB smaller than the
  CUDA wheels.
- Sessions are in-memory and reset on restart.
- `.env` is gitignored and never shipped; pass secrets with `--env-file` at
  `docker run` time.

## Verify locally

```bash
uv run python smoke_test.py
```
