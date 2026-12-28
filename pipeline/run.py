"""Run the IMDb movie and TV-series ingestion, preprocessing, and analysis pipeline."""

import argparse
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import run_movie_analysis, run_tv_analysis
from src.ingest import get_spark, run_ingest
from src.preprocessing import run_movie_silver
from src.preprocessing_tv import run_tv_silver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("pipeline.run")
PIPELINE_STAGES = ("ingest", "preprocess", "analysis", "all")


def run_pipeline(stage: str) -> None:
    """Run one stage or the full data-to-analysis workflow.

    Args:
        stage: One of ingest, preprocess, analysis, or all.

    Returns:
        None.

    Raises:
        ValueError: If the requested stage is unknown.
        Exception: Logs and re-raises stage failures.
    """
    if stage not in PIPELINE_STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {PIPELINE_STAGES}.")

    started = time.perf_counter()
    spark = get_spark()
    try:
        log.info("Starting IMDb movie and TV analysis pipeline (stage=%s)", stage)
        if stage in ("ingest", "all"):
            log.info("=== BRONZE INGESTION ===")
            run_ingest(spark)
        if stage in ("preprocess", "all"):
            log.info("=== SILVER MOVIE AND TV SERIES PREPROCESSING ===")
            run_movie_silver(spark)
            run_tv_silver(spark)
        if stage in ("analysis", "all"):
            log.info("=== GOLD MOVIE AND TV ANALYSIS TABLES ===")
            run_movie_analysis(spark)
            run_tv_analysis(spark)
        log.info("Pipeline completed in %.1f seconds", time.perf_counter() - started)
    except Exception:
        log.error("Pipeline failed at stage %s:\n%s", stage, traceback.format_exc())
        raise
    finally:
        try:
            spark.stop()
            log.info("SparkSession stopped")
        except Exception:
            # Preserve the primary stage failure if the JVM already exited.
            log.warning("SparkSession could not be stopped cleanly; the Spark JVM may already have exited.", exc_info=True)


def main() -> None:
    """Parse command-line arguments and start the selected pipeline stage.

    Args:
        None.

    Returns:
        None.

    Raises:
        SystemExit: For invalid command-line arguments.
    """
    parser = argparse.ArgumentParser(description="CineAnalytics IMDb movie and TV-series analysis pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Run ingestion through Gold analysis")
    group.add_argument("--stage", choices=PIPELINE_STAGES[:-1], help="Run one pipeline stage")
    args = parser.parse_args()
    run_pipeline("all" if args.all else args.stage)


if __name__ == "__main__":
    main()
