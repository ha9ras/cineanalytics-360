"""Central paths and runtime configuration for the analysis pipeline."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMDB_DIR = DATA_DIR / "imdb"
MOVIELENS_DIR = DATA_DIR / "movielens" / "ml-32m"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
MODELS_DIR = PROJECT_ROOT / "models"
RECOMMENDER_MODEL_DIR = MODELS_DIR / "recommender"

BRONZE = {
    "basics": BRONZE_DIR / "basics",
    "ratings": BRONZE_DIR / "ratings",
    "episodes": BRONZE_DIR / "episodes",
}

SILVER = {"movies": SILVER_DIR / "movies", "tv_series": SILVER_DIR / "tv_series"}
GOLD = {
    "movie_analysis": GOLD_DIR / "movie_analysis",
    "tv_analysis": GOLD_DIR / "tv_analysis",
}
PREPROCESSING_REPORT = GOLD_DIR / "preprocessing_report.json"
TV_PREPROCESSING_REPORT = GOLD_DIR / "tv_preprocessing_report.json"

IMDB_FILES = {
    "basics": IMDB_DIR / "title.basics.tsv.gz",
    "ratings": IMDB_DIR / "title.ratings.tsv.gz",
    "episodes": IMDB_DIR / "title.episode.tsv.gz",
}

IMDB_NULL = "\\N"
PREP = {"min_votes": 50, "broadcast_threshold": "50MB"}


def get_spark_memory_mb(max_ram_fraction: float = 0.75) -> int:
    """Return a Spark heap size capped to a fraction of host RAM.

    Args:
        max_ram_fraction: Maximum fraction of physical memory for Spark.

    Returns:
        JVM heap limit in megabytes.

    Raises:
        OSError: Propagates unexpected system memory lookup failures.
    """
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        total_mb = total_bytes // (1024 * 1024)
        return max(1024, int(total_mb * max(0.25, max_ram_fraction - 0.10)))
    except (ValueError, AttributeError, OSError):
        return 4096


_SPARK_MEM_MB = get_spark_memory_mb()
SPARK_CONFIG = {
    "app_name": "CineAnalytics360_MovieAnalysis",
    "master": os.getenv("SPARK_MASTER", "local[*]"),
    "driver_memory": os.getenv("SPARK_DRIVER_MEMORY", f"{_SPARK_MEM_MB}m"),
    "executor_memory": os.getenv("SPARK_EXECUTOR_MEMORY", f"{_SPARK_MEM_MB}m"),
    "shuffle_parts": os.getenv("SPARK_SHUFFLE_PARTITIONS", "8"),
    "memory_fraction": "0.6",
    "worker_memory": "512m",
}
