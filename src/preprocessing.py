"""
src/preprocessing.py
--------------------
Silver Layer — Movie table.

Builds the cleaned, enriched Silver movies DataFrame by:
  1. Joining IMDb basics (movies only) and ratings.
  2. Casting and filtering null/low-quality rows.
  3. Computing descriptive fields: decade, genres, and a rating-popularity proxy.
  4. Writing data/silver/movies/ as Parquet.

IMDb-only note:
  The rating-popularity proxy is averageRating * log(numVotes + 1).
  It is not box-office revenue, ROI, or a pre-release success prediction.

Usage:
    python src/preprocessing.py
"""

import logging
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from pyspark import StorageLevel
from pipeline.config import BRONZE, SILVER, PREP, PREPROCESSING_REPORT
from src.ingest import get_spark

log = logging.getLogger("preprocessing.movies")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_bronze(spark: SparkSession) -> dict[str, DataFrame]:
    """
    Load all Bronze Parquet tables into a dict of DataFrames.

    Args:
        spark: Active SparkSession.

    Returns:
        Dict with keys: basics and ratings.

    Raises:
        Exception: Logged on any read failure.
    """
    try:
        return {
            "basics":     spark.read.parquet(str(BRONZE["basics"])),
            "ratings":    spark.read.parquet(str(BRONZE["ratings"])),
        }
    except Exception:
        log.error("Failed to load Bronze tables:\n%s", traceback.format_exc())
        raise


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_silver_movies(
    spark: SparkSession, bronze: dict[str, DataFrame] | None = None
) -> DataFrame:
    """
    Construct the Silver movies DataFrame from Bronze tables.

    Steps:
      1. Filter basics to movies only.
      2. Inner join with ratings (keep only rated movies).
      3. Apply the configured minimum-vote filter.
      4. Compute descriptive fields while retaining observed rating and vote values.

    Args:
        spark: Active SparkSession.
        bronze: Optional already-loaded Bronze tables, used to share reads with the audit.

    Returns:
        Cleaned Silver movies DataFrame ready for exploratory analysis.

    Raises:
        Exception: Logged and re-raised on any failure.
    """
    try:
        bronze = bronze or load_bronze(spark)

        # --- Step 1: Movies only from basics ---
        df_basics = (
            bronze["basics"]
            .filter(F.col("titleType") == "movie")
            .filter(F.col("startYear").isNotNull())
            .select(
                "tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres"
            )
        )

        # --- Step 2: Inner join with ratings ---
        df_rated = df_basics.join(bronze["ratings"], on="tconst", how="inner")

        # --- Step 3: Quality filter ---
        df_rated = df_rated.filter(
            F.col("numVotes") >= PREP["min_votes"]
        )

        # --- Step 4: Derived features ---
        df_rated = (
            df_rated
            .withColumn("release_decade",
                        (F.col("startYear") / 10).cast("integer") * 10)
            .withColumn("is_recent",
                        F.when(F.col("startYear") >= 2010, 1).otherwise(0))
            .withColumn("log_votes",
                        F.log(F.col("numVotes").cast(DoubleType()) + 1.0))
            .withColumn("log_runtime",
                        F.log(F.col("runtimeMinutes").cast(DoubleType()) + 1.0))
            .withColumn("genre_list",
                        F.split(F.coalesce(F.col("genres"), F.lit("Unknown")), ","))
            .withColumn("primary_genre",
                        F.split(F.coalesce(F.col("genres"), F.lit("Unknown")), ",").getItem(0))
            .withColumn("num_genres",
                        F.size(F.split(F.coalesce(F.col("genres"), F.lit("Unknown")), ",")))
            .withColumn("rating_popularity_score",
                        F.col("averageRating") * F.log(F.col("numVotes").cast(DoubleType()) + 1.0))
        )

        df_silver = df_rated

        log.info("Silver movies — schema:")
        df_silver.printSchema()

        return df_silver

    except Exception:
        log.error("Failed to build Silver movies:\n%s", traceback.format_exc())
        raise


def run_movie_silver(spark: SparkSession) -> None:
    """
    Build Silver movies and persist a data-cleaning audit for the dashboard.

    Args:
        spark: Active SparkSession.

    Raises:
        Exception: Logged and re-raised on Spark or report write failures.
    """
    try:
        bronze = load_bronze(spark)
        basics_counts = bronze["basics"].agg(
            F.count("*").alias("raw_basics_rows"),
            F.sum(F.when(F.col("titleType") == "movie", 1).otherwise(0)).alias("movie_type_rows"),
            F.sum(
                F.when((F.col("titleType") == "movie") & F.col("startYear").isNotNull(), 1).otherwise(0)
            ).alias("movie_with_year_rows"),
        ).first().asDict()
        movie_basics = (
            bronze["basics"]
            .filter((F.col("titleType") == "movie") & F.col("startYear").isNotNull())
            .select("tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres")
        )
        joined_counts = movie_basics.join(bronze["ratings"], on="tconst", how="inner").agg(
            F.count("*").alias("matched_rating_rows"),
            F.sum(F.when(F.col("numVotes") >= PREP["min_votes"], 1).otherwise(0)).alias("vote_threshold_rows"),
        ).first().asDict()
        df = build_silver_movies(spark, bronze=bronze).persist(StorageLevel.MEMORY_AND_DISK)
        try:
            metrics = df.agg(
                F.count("*").alias("retained_rows"),
                F.sum(F.when(F.col("runtimeMinutes").isNull(), 1).otherwise(0)).alias("missing_runtime_rows"),
                F.sum(F.when(F.col("genres").isNull(), 1).otherwise(0)).alias("missing_genres_rows"),
                F.sum(F.when(F.col("runtimeMinutes") <= 0, 1).otherwise(0)).alias("nonpositive_runtime_rows"),
            ).first().asDict()
            report = {
                "raw_basics_rows": int(basics_counts["raw_basics_rows"] or 0),
                "movie_type_rows": int(basics_counts["movie_type_rows"] or 0),
                "movie_with_year_rows": int(basics_counts["movie_with_year_rows"] or 0),
                "matched_rating_rows": int(joined_counts["matched_rating_rows"] or 0),
                "vote_threshold_rows": int(joined_counts["vote_threshold_rows"] or 0),
                "retained_movie_rows": int(metrics["retained_rows"] or 0),
                "min_votes": PREP["min_votes"],
                "missing_runtime_rows": int(metrics["missing_runtime_rows"] or 0),
                "missing_genres_rows": int(metrics["missing_genres_rows"] or 0),
                "nonpositive_runtime_rows": int(metrics["nonpositive_runtime_rows"] or 0),
                "movie_funnel": [
                    {"stage": "All IMDb title basics rows", "rows": int(basics_counts["raw_basics_rows"] or 0)},
                    {"stage": "Rows identified as movies", "rows": int(basics_counts["movie_type_rows"] or 0)},
                    {"stage": "Movies with a known release year", "rows": int(basics_counts["movie_with_year_rows"] or 0)},
                    {"stage": "Movies matched to IMDb ratings", "rows": int(joined_counts["matched_rating_rows"] or 0)},
                    {"stage": f"Movies with at least {PREP['min_votes']} votes (retained)", "rows": int(metrics["retained_rows"] or 0)},
                ],
                "cleaning_steps": [
                    "Replace IMDb \\N null sentinels during Bronze ingestion.",
                    "Keep titleType=movie, then require a known startYear.",
                    "Inner join movie metadata with IMDb ratings by tconst.",
                    f"Keep rows with numVotes >= {PREP['min_votes']}; the funnel shows each step separately.",
                    "Derive release decade, genre fields, and log transforms; retain runtime extremes for review.",
                ],
                "runtime_policy": "Missing and nonpositive runtimes are reported; no runtime clipping or outlier removal is applied.",
            }
            out = str(SILVER["movies"])
            log.info("Writing Silver/movies → %s", out)
            df.write.mode("overwrite").parquet(out)
            PREPROCESSING_REPORT.parent.mkdir(parents=True, exist_ok=True)
            PREPROCESSING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
            log.info("Silver/movies written — %d rows.", report["retained_movie_rows"])
            log.info("Preprocessing audit written → %s", PREPROCESSING_REPORT)
        finally:
            df.unpersist()
    except Exception:
        log.error("Failed to build or save Silver preprocessing audit:\n%s", traceback.format_exc())
        raise


if __name__ == "__main__":
    spark = get_spark()
    try:
        run_movie_silver(spark)
    finally:
        spark.stop()
