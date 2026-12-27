"""Local entrypoint for running the AniRec FastAPI app."""

from __future__ import annotations

import os

import uvicorn

from src.utils.logging import configure_logging


def main() -> None:
    """Run the API server with env-configurable host/port."""
    configure_logging()
    on_render = os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes", "on"}
    host = os.getenv("HOST", "0.0.0.0" if on_render else "127.0.0.1")
    port = int(os.getenv("PORT", "10000" if on_render else "8000"))
    reload_enabled = os.getenv("RELOAD", "false").lower() in {"1", "true", "yes", "on"}
    uvicorn.run("src.app:app", host=host, port=port, reload=reload_enabled)


if __name__ == "__main__":
    main()
