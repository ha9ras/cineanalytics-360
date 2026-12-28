"""Download and extract GroupLens MovieLens 32M dataset for recommender training."""

import argparse
import logging
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

LOG = logging.getLogger("download_movielens_data")
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"
MOVIELENS_BASE_DIR = PROJECT_ROOT / "data" / "movielens"
MOVIELENS_ZIP = MOVIELENS_BASE_DIR / "ml-32m.zip"
MOVIELENS_EXTRACTED = MOVIELENS_BASE_DIR / "ml-32m"
REQUIRED_FILES = ("ratings.csv", "movies.csv", "links.csv", "tags.csv")
CHUNK_SIZE = 1024 * 1024


def download_zip(url: str, destination: Path, force: bool = False) -> bool:
    """Stream MovieLens archive atomically to disk.

    Args:
        url: Official GroupLens zip URL.
        destination: Local zip file destination.
        force: Redownload even if file already exists.

    Returns:
        True if downloaded, False if skipped.

    Raises:
        requests.RequestException: If HTTP download fails.
        OSError: If disk write fails.
    """
    if destination.exists() and not force:
        LOG.info("Archive already present; skipping download: %s", destination)
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with requests.get(
            url,
            stream=True,
            timeout=120,
            headers={"User-Agent": "CineAnalytics360-recommender-setup/1.0"},
        ) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if chunk:
                        tmp_file.write(chunk)
        tmp_path.replace(destination)
        LOG.info("Downloaded %s (%.1f MB)", destination, destination.stat().st_size / 1e6)
        return True
    except Exception:
        LOG.error("Download failed for %s:\n%s", url, traceback.format_exc())
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()
        raise


def extract_required_files(zip_path: Path, out_dir: Path, force: bool = False) -> int:
    """Extract required MovieLens CSV files from archive.

    Args:
        zip_path: Path to downloaded ml-32m.zip.
        out_dir: Target directory for extracted CSVs.
        force: Overwrite existing CSV files if True.

    Returns:
        Number of files extracted.

    Raises:
        zipfile.BadZipFile: If archive is corrupted.
        KeyError: If expected archive member is missing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as archive:
        for name in REQUIRED_FILES:
            target = out_dir / name
            if target.exists() and not force:
                LOG.info("Already extracted; skipping: %s", target)
                continue
            member = f"ml-32m/{name}"
            with archive.open(member) as src, open(target, "wb") as dst:
                while chunk := src.read(CHUNK_SIZE):
                    dst.write(chunk)
            LOG.info("Extracted %s (%.1f MB)", target, target.stat().st_size / 1e6)
            extracted += 1
    return extracted


def run_setup(dry_run: bool = False, force: bool = False) -> None:
    """Download and extract MovieLens 32M files.

    Args:
        dry_run: Log planned actions without network or disk writes.
        force: Force re-download and re-extraction.

    Returns:
        None.
    """
    if dry_run:
        LOG.info("DRY RUN: would ensure %s from %s", MOVIELENS_ZIP, MOVIELENS_URL)
        for name in REQUIRED_FILES:
            target = MOVIELENS_EXTRACTED / name
            LOG.info("DRY RUN: would ensure %s", target)
        return

    all_ready = all((MOVIELENS_EXTRACTED / name).exists() for name in REQUIRED_FILES)
    if all_ready and not force:
        LOG.info("All required MovieLens 32M CSVs already exist at %s", MOVIELENS_EXTRACTED)
        return

    download_zip(MOVIELENS_URL, MOVIELENS_ZIP, force=force)
    extract_required_files(MOVIELENS_ZIP, MOVIELENS_EXTRACTED, force=force)


def main() -> int:
    """CLI entry point for MovieLens 32M setup."""
    parser = argparse.ArgumentParser(description="Download and extract MovieLens 32M dataset.")
    parser.add_argument("--dry-run", action="store_true", help="Preview actions without changes.")
    parser.add_argument("--force", action="store_true", help="Force redownload and re-extraction.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        run_setup(dry_run=args.dry_run, force=args.force)
        return 0
    except Exception:
        LOG.error("MovieLens setup failed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
