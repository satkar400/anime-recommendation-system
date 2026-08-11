# Runtime image for the Anime Recommendation System (Oracle Cloud / generic deploy).
# Frontend (static/) and API are served from the same origin, so session
# cookies and the /api/* calls work without CORS/proxy configuration.
FROM python:3.11-slim

WORKDIR /app

# libgomp1 is required by the lightgbm/scikit-learn manylinux wheels at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch: the similarity matrix pickle stores torch tensors. Using the
# CPU index keeps the image ~2 GB smaller than the default CUDA wheels.
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
