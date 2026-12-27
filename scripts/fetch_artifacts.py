"""CLI for downloading AniRec artifacts from the configured Hugging Face repository."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recsys.loader import get_artifacts_dir, sync_artifacts
from src.utils.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download AniRec artifacts from Hugging Face.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Destination directory (defaults to ARTIFACTS_DIR or ./artifacts).",
    )
    parser.add_argument("--force", action="store_true", help="Redownload files even if present locally.")
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also fetch optional heavy artifacts when their ENABLE_ALS/ENABLE_FAISS flags are set.",
    )
    args = parser.parse_args(argv)

    configure_logging()
    target_dir = (args.artifacts_dir or get_artifacts_dir()).resolve()
    try:
        downloaded = sync_artifacts(
            artifacts_dir=target_dir,
            include_optional=args.include_optional,
            force=args.force,
        )
    except Exception as exc:
        logging.getLogger(__name__).error("artifact_fetch_failed: %s", exc)
        return 1

    if downloaded:
        print(f"Downloaded {len(downloaded)} artifact(s) to {target_dir}: {', '.join(downloaded)}")
    else:
        print(f"All configured artifacts are already present in {target_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
