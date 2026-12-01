from dataclasses import dataclass
from pathlib import Path

from src.utils.logging import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
STATIC_DIR = PROJECT_ROOT / "static"


@dataclass
class data_config:
    dataframe: Path = ARTIFACTS_DIR / "anime_data_25_cleaned.csv"
    similarity_matrix: Path = ARTIFACTS_DIR / "similarity_matrix_MiniLM_384d.pkl"
    als_model: Path = ARTIFACTS_DIR / "als_model.pkl"
    ranking_model: Path = ARTIFACTS_DIR / "lightgbm_ranking_v1.pkl"
    image_urls: Path = ARTIFACTS_DIR / "image_url.csv"

    # Blend weights used for personalized scoring
    base_weight: float = 0.25      # LightGBM base quality prior
    content_weight: float = 0.35   # personalized content similarity
    collab_weight: float = 0.40    # personalized ALS user-vector scoring

    # Default anonymous user id used by the (user-agnostic) ranking model
    default_user: int = 310000

    def validate(self) -> None:
        '''
        Ensuring that all the required files are present and are available in the directory
        '''
        missing = [
            str(p)
            for p in (self.dataframe, self.similarity_matrix, self.als_model,
                      self.ranking_model, self.image_urls)
            if not Path(p).exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Missing machine-learning artifact(s). Refusing to start: " + ", ".join(missing)
            )


logger.info("Config loaded from %s", PROJECT_ROOT)
