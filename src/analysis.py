"""Build non-model Gold tables for descriptive movie and TV analysis."""

import logging
import traceback

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from pipeline.config import GOLD, SILVER

log = logging.getLogger("analysis.movies")

MOVIE_ANALYSIS_COLUMNS = [
    "tconst",
    "primaryTitle",
    "startYear",
    "release_decade",
    "runtimeMinutes",
    "genres",
    "genre_list",
    "primary_genre",
    "num_genres",
    "averageRating",
    "numVotes",
    "log_votes",
    "log_runtime",
    "rating_popularity_score",
]
TV_ANALYSIS_COLUMNS = [
    "tconst", "primaryTitle", "startYear", "endYear", "genres", "genre_list",
    "primary_genre", "num_genres", "episode_count", "season_count",
    "rated_episode_count", "average_episode_rating", "total_episode_votes",
    "avg_episode_votes",
]


def build_movie_analysis(spark: SparkSession) -> DataFrame:
    """Select descriptive fields for the Gold movie analysis table.

    Args:
        spark: Active SparkSession used to read the Silver movie table.

    Returns:
        Silver movie rows with descriptive fields and no model vectors/labels.

    Raises:
        ValueError: If required descriptive columns are missing from Silver.
        Exception: Logs and re-raises Spark read or transformation failures.
    """
    try:
        df_movies = spark.read.parquet(str(SILVER["movies"]))
        required = {"tconst", "primaryTitle", "startYear", "averageRating", "numVotes"}
        missing = sorted(required - set(df_movies.columns))
        if missing:
            raise ValueError(f"Silver movies is missing required analysis columns: {missing}")

        # Silver may come from an older model-oriented run. Derive the descriptive
        # score here when absent so the active Gold schema stays stable.
        if "rating_popularity_score" not in df_movies.columns:
            df_movies = df_movies.withColumn(
                "rating_popularity_score",
                F.col("averageRating") * F.log(F.col("numVotes").cast("double") + 1.0),
            )

        selected = [column for column in MOVIE_ANALYSIS_COLUMNS if column in df_movies.columns]
        return df_movies.select(*selected).dropDuplicates(["tconst"])
    except Exception:
        log.error("Failed to build Gold movie analysis table:\n%s", traceback.format_exc())
        raise


def run_movie_analysis(spark: SparkSession) -> None:
    """Persist the descriptive Gold table for the dashboard.

    Args:
        spark: Active SparkSession used for the Gold table write.

    Returns:
        None.

    Raises:
        Exception: Logs and re-raises Spark count or Parquet write failures.
    """
    df_movies = build_movie_analysis(spark).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        row_count = df_movies.count()
        output = str(GOLD["movie_analysis"])
        df_movies.write.mode("overwrite").parquet(output)
        log.info("Gold movie analysis written: %s (%s rows)", output, f"{row_count:,}")
    except Exception:
        log.error("Failed to write Gold movie analysis:\n%s", traceback.format_exc())
        raise
    finally:
        df_movies.unpersist()


def build_tv_analysis(spark: SparkSession) -> DataFrame:
    """Select series-level fields for the Gold TV analysis table.

    Args:
        spark: Active SparkSession used to read the Silver series table.

    Returns:
        One descriptive Gold row per TV series or mini-series.

    Raises:
        ValueError: If Silver TV data lacks required series identifiers.
        Exception: Logs and re-raises Spark read or transform failures.
    """
    try:
        df_tv = spark.read.parquet(str(SILVER["tv_series"]))
        required = {"tconst", "primaryTitle", "episode_count", "season_count"}
        missing = sorted(required - set(df_tv.columns))
        if missing:
            raise ValueError(f"Silver TV is missing required series columns: {missing}")
        selected = [column for column in TV_ANALYSIS_COLUMNS if column in df_tv.columns]
        return df_tv.select(*selected).dropDuplicates(["tconst"])
    except Exception:
        log.error("Failed to build Gold TV analysis table:\n%s", traceback.format_exc())
        raise


def run_tv_analysis(spark: SparkSession) -> None:
    """Persist the series-level Gold TV analysis table.

    Args:
        spark: Active SparkSession used for the Gold table write.

    Returns:
        None.

    Raises:
        Exception: Logs and re-raises Spark count or Parquet write failures.
    """
    df_tv = build_tv_analysis(spark).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        row_count = df_tv.count()
        output = str(GOLD["tv_analysis"])
        df_tv.write.mode("overwrite").parquet(output)
        log.info("Gold TV analysis written: %s (%s series rows)", output, f"{row_count:,}")
    except Exception:
        log.error("Failed to write Gold TV analysis:\n%s", traceback.format_exc())
        raise
    finally:
        df_tv.unpersist()
