"""
src/ingest.py
-------------
Bronze Layer: reads raw IMDb TSV.gz files into Parquet format.

Responsibilities:
  - Create a shared SparkSession.
  - Read each TSV.gz with the correct schema hint.
  - Replace IMDb null sentinel \\N with SQL NULL for every column.
  - Write output to data/bronze/<table>/ as Parquet (overwrite mode).

Usage:
    python src/ingest.py
    # or via orchestrator:
    python pipeline/run.py --stage ingest
"""

import logging
import sys
import traceback
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pipeline.config import (
    SPARK_CONFIG, IMDB_FILES, BRONZE, IMDB_NULL
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# Spark session
# ---------------------------------------------------------------------------

def get_spark() -> SparkSession:
    """
    Create or retrieve the shared SparkSession for the pipeline.

    Returns:
        A configured SparkSession instance.
    """
    return (
        SparkSession.builder
        .appName(SPARK_CONFIG["app_name"])
        .master(SPARK_CONFIG["master"])
        .config("spark.driver.memory",          SPARK_CONFIG["driver_memory"])
        .config("spark.executor.memory",         SPARK_CONFIG["executor_memory"])
        .config("spark.memory.fraction",         SPARK_CONFIG["memory_fraction"])
        .config("spark.python.worker.memory",    SPARK_CONFIG["worker_memory"])
        .config("spark.sql.shuffle.partitions",  SPARK_CONFIG["shuffle_parts"])
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


# ---------------------------------------------------------------------------
# Null-sentinel replacement
# ---------------------------------------------------------------------------

def replace_null_sentinel(df: DataFrame, sentinel: str = IMDB_NULL) -> DataFrame:
    """
    Replace the IMDb null sentinel value (\\N) with SQL NULL across all columns.

    Args:
        df:       Input PySpark DataFrame.
        sentinel: The string value used as null marker (default: "\\N").

    Returns:
        DataFrame with sentinel values replaced by None in all string columns.
    """
    for col_name in df.columns:
        df = df.withColumn(
            col_name,
            F.when(F.col(col_name) == sentinel, None).otherwise(F.col(col_name))
        )
    return df


# ---------------------------------------------------------------------------
# Per-table ingest functions
# ---------------------------------------------------------------------------

def ingest_basics(spark: SparkSession) -> None:
    """
    Ingest title.basics.tsv.gz → Bronze Parquet.
    Columns: tconst, titleType, primaryTitle, originalTitle,
             isAdult, startYear, endYear, runtimeMinutes, genres.

    Args:
        spark: Active SparkSession.

    Raises:
        Exception: Logged and re-raised on read/write failure.
    """
    log.info("Ingesting title.basics ...")
    try:
        df = (
            spark.read
            .option("sep", "\t")
            .option("header", True)
            .option("quote", "")
            .csv(str(IMDB_FILES["basics"]))
        )
        df = replace_null_sentinel(df)
        df = (
            df.withColumn("isAdult",        F.col("isAdult").cast("integer"))
              .withColumn("startYear",       F.col("startYear").cast("integer"))
              .withColumn("endYear",         F.col("endYear").cast("integer"))
              .withColumn("runtimeMinutes",  F.col("runtimeMinutes").cast("integer"))
        )
        _write_bronze(df, "basics")
    except Exception:
        log.error("Failed to ingest basics:\n%s", traceback.format_exc())
        raise


def ingest_ratings(spark: SparkSession) -> None:
    """
    Ingest title.ratings.tsv.gz → Bronze Parquet.
    Columns: tconst, averageRating, numVotes.

    Args:
        spark: Active SparkSession.

    Raises:
        Exception: Logged and re-raised on read/write failure.
    """
    log.info("Ingesting title.ratings ...")
    try:
        df = (
            spark.read
            .option("sep", "\t")
            .option("header", True)
            .option("quote", "")
            .csv(str(IMDB_FILES["ratings"]))
        )
        df = replace_null_sentinel(df)
        df = (
            df.withColumn("averageRating", F.col("averageRating").cast("double"))
              .withColumn("numVotes",       F.col("numVotes").cast("integer"))
        )
        _write_bronze(df, "ratings")
    except Exception:
        log.error("Failed to ingest ratings:\n%s", traceback.format_exc())
        raise


def ingest_episodes(spark: SparkSession) -> None:
    """Ingest IMDb episode-to-series mappings into Bronze Parquet.

    Args:
        spark: Active SparkSession.

    Returns:
        None.

    Raises:
        Exception: Logs and re-raises read or write failures.
    """
    log.info("Ingesting title.episode ...")
    try:
        df = (
            spark.read.option("sep", "\t")
            .option("header", True)
            .option("quote", "")
            .csv(str(IMDB_FILES["episodes"]))
        )
        df = replace_null_sentinel(df)
        df = (
            df.withColumn("seasonNumber", F.col("seasonNumber").cast("integer"))
            .withColumn("episodeNumber", F.col("episodeNumber").cast("integer"))
        )
        _write_bronze(df, "episodes")
    except Exception:
        log.error("Failed to ingest episodes:\n%s", traceback.format_exc())
        raise


# ---------------------------------------------------------------------------
# Writer helper
# ---------------------------------------------------------------------------

def _write_bronze(df: DataFrame, table: str) -> None:
    """
    Write a DataFrame to the Bronze Parquet path for the given table name.

    Args:
        df:    DataFrame to persist.
        table: Key into the BRONZE path dict (e.g. "basics").

    Raises:
        KeyError: If table is not a recognised Bronze key.
    """
    out_path = str(BRONZE[table])
    log.info("Writing Bronze/%s → %s  (rows≈%s)", table, out_path, "?")
    df.write.mode("overwrite").parquet(out_path)
    log.info("✅  Bronze/%s written.", table)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_ingest(spark: SparkSession) -> None:
    """
    Run the IMDb basics, ratings, and episode mapping ingest jobs.

    Args:
        spark: Active SparkSession.

    Raises:
        Exception: Any ingest failure halts the pipeline.
    """
    ingest_basics(spark)
    ingest_ratings(spark)
    ingest_episodes(spark)
    log.info("🏁  IMDb Bronze tables written successfully.")


if __name__ == "__main__":
    spark = get_spark()
    try:
        run_ingest(spark)
    finally:
        spark.stop()
