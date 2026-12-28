"""Aggregate IMDb episode records into one cleaned row per TV series."""

import json
import logging
import traceback
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from pipeline.config import BRONZE, SILVER, TV_PREPROCESSING_REPORT
from src.ingest import get_spark

log = logging.getLogger("preprocessing.tv")


def load_tv_bronze(spark: SparkSession) -> dict[str, DataFrame]:
    """Load the IMDb basics, episode mapping, and ratings Parquet tables.

    Args:
        spark: Active SparkSession.

    Returns:
        Bronze DataFrames keyed by basics, episodes, and ratings.

    Raises:
        Exception: Logs and re-raises Parquet read failures.
    """
    try:
        return {
            "basics": spark.read.parquet(str(BRONZE["basics"])),
            "episodes": spark.read.parquet(str(BRONZE["episodes"])),
            "ratings": spark.read.parquet(str(BRONZE["ratings"])),
        }
    except Exception:
        log.error("Failed to load TV Bronze tables:\n%s", traceback.format_exc())
        raise


def build_silver_tv(spark: SparkSession, bronze: dict[str, DataFrame] | None = None) -> DataFrame:
    """Build one Silver row per TV series from episode-level source records.

    TV series and mini-series are selected from title basics. Episode mappings
    are grouped by parentTconst before joining, so episodes never appear as
    independent output rows. Series without episode mappings remain in the
    output with zero episode and season counts.

    Args:
        spark: Active SparkSession.
        bronze: Optional already-loaded Bronze tables.

    Returns:
        One descriptive DataFrame row per IMDb TV series or mini-series.

    Raises:
        Exception: Logs and re-raises Spark transformation failures.
    """
    try:
        bronze = bronze or load_tv_bronze(spark)
        series = (
            bronze["basics"]
            .filter(F.col("titleType").isin("tvSeries", "tvMiniSeries"))
            .select(
                F.col("tconst"),
                F.col("primaryTitle"),
                F.col("startYear"),
                F.col("endYear"),
                F.col("genres"),
            )
            .dropDuplicates(["tconst"])
        )
        tv_parent_ids = series.select(F.col("tconst").alias("parentTconst"))
        relevant_episodes = bronze["episodes"].join(
            F.broadcast(tv_parent_ids), on="parentTconst", how="inner"
        )
        episode_details = relevant_episodes.join(bronze["ratings"], on="tconst", how="left")
        episode_summary = episode_details.groupBy("parentTconst").agg(
            F.count("tconst").alias("episode_count"),
            F.countDistinct("seasonNumber").alias("season_count"),
            F.count("averageRating").alias("rated_episode_count"),
            F.avg("averageRating").alias("average_episode_rating"),
            F.sum("numVotes").alias("total_episode_votes"),
            F.avg("numVotes").alias("avg_episode_votes"),
        )
        tv = (
            series.join(
                episode_summary,
                series["tconst"] == episode_summary["parentTconst"],
                how="left",
            )
            .drop("parentTconst")
            .withColumn("episode_count", F.coalesce(F.col("episode_count"), F.lit(0)))
            .withColumn("season_count", F.coalesce(F.col("season_count"), F.lit(0)))
            .withColumn("rated_episode_count", F.coalesce(F.col("rated_episode_count"), F.lit(0)))
            .withColumn("total_episode_votes", F.coalesce(F.col("total_episode_votes"), F.lit(0)))
            .withColumn("genre_list", F.split(F.coalesce(F.col("genres"), F.lit("Unknown")), ","))
            .withColumn("primary_genre", F.element_at(F.col("genre_list"), 1))
            .withColumn("num_genres", F.size(F.col("genre_list")))
        )
        return tv
    except Exception:
        log.error("Failed to build Silver TV series:\n%s", traceback.format_exc())
        raise


def run_tv_silver(spark: SparkSession) -> None:
    """Write series-level Silver Parquet and a dashboard preprocessing audit.

    Args:
        spark: Active SparkSession.

    Returns:
        None.

    Raises:
        Exception: Logs and re-raises Spark or report write failures.
    """
    try:
        bronze = load_tv_bronze(spark)
        output = str(SILVER["tv_series"])
        build_silver_tv(spark, bronze=bronze).write.mode("overwrite").parquet(output)

        # Read the compact series output for audit metrics. This avoids caching the
        # much larger episode-to-series aggregation in JVM memory before writing.
        written_tv = spark.read.parquet(output)
        stats = written_tv.agg(
            F.count("*").alias("series_rows"),
            F.sum(F.when(F.col("episode_count") > 0, 1).otherwise(0)).alias("series_with_episodes"),
            F.sum("episode_count").alias("mapped_episode_rows"),
            F.sum(F.when(F.col("startYear").isNull(), 1).otherwise(0)).alias("missing_series_year_rows"),
        ).first().asDict()
        report = {
            "series_rows": int(stats["series_rows"] or 0),
            "series_with_episodes": int(stats["series_with_episodes"] or 0),
            "series_without_episode_mappings": int(stats["series_rows"] or 0) - int(stats["series_with_episodes"] or 0),
            "episode_rows_represented_in_series_aggregates": int(stats["mapped_episode_rows"] or 0),
            "missing_series_year_rows": int(stats["missing_series_year_rows"] or 0),
            "output_grain": "One row per titleType tvSeries or tvMiniSeries, grouped by IMDb parentTconst.",
            "aggregation_fields": [
                "Episode count and distinct season count per series.",
                "Rated episode count, mean episode rating, total and mean episode votes.",
            ],
            "episode_policy": "Only episodes mapped to a TV series are aggregated by parentTconst; they are not emitted as standalone TV rows.",
        }
        TV_PREPROCESSING_REPORT.parent.mkdir(parents=True, exist_ok=True)
        TV_PREPROCESSING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("Silver TV series written — %d series rows at %s", report["series_rows"], output)
    except Exception:
        log.error("Failed to write Silver TV series:\n%s", traceback.format_exc())
        raise


if __name__ == "__main__":
    spark = get_spark()
    try:
        run_tv_silver(spark)
    finally:
        spark.stop()
