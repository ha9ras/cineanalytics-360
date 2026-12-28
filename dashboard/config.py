"""Dashboard paths and visual palette; no Spark or model dependencies."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECOMMENDER_MODEL_DIR = PROJECT_ROOT / "models" / "recommender"
GOLD_PATHS = {
    "movies": PROJECT_ROOT / "data" / "gold" / "movie_analysis",
    "tv_series": PROJECT_ROOT / "data" / "gold" / "tv_analysis",
    "preprocessing_report": PROJECT_ROOT / "data" / "gold" / "preprocessing_report.json",
    "tv_preprocessing_report": PROJECT_ROOT / "data" / "gold" / "tv_preprocessing_report.json",
}
PALETTE = {
    "primary": "#E50914",
    "secondary": "#F5C518",
    "tertiary": "#4C78A8",
    "text": "#FFFFFF",
    "muted": "#808080",
}
