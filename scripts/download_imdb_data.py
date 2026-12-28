"""Download the IMDb non-commercial TSV datasets used by this project."""

import argparse
import logging
import sys
import tempfile
import traceback
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import IMDB_FILES

LOG = logging.getLogger("download_imdb_data")
BASE_URL = "https://datasets.imdbws.com"
CHUNK_SIZE = 1024 * 1024


def download_file(url: str, destination: Path, force: bool = False) -> bool:
    """Stream one dataset to disk, publishing it only after a complete download.

    Args:
        url: Official IMDb dataset URL.
        destination: Local target path.
        force: Replace an existing target when true.

    Returns:
        True if a new file was downloaded, otherwise false when skipped.

    Raises:
        HTTPError: The source server returned an unsuccessful response.
        URLError: The source could not be reached.
        OSError: A local file operation failed.
    """
    if destination.exists() and not force:
        LOG.info("Already present; skipping: %s", destination)
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "CineAnalytics360-data-setup/1.0"})
    temporary_path = None
    try:
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, prefix=f".{destination.name}.", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                while chunk := response.read(CHUNK_SIZE):
                    temporary_file.write(chunk)
        temporary_path.replace(destination)
        LOG.info("Downloaded %s", destination)
        return True
    except Exception:
        LOG.error("Download failed for %s:\n%s", url, traceback.format_exc())
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise


def run_downloads(dry_run: bool = False, force: bool = False) -> int:
    """Download all datasets required by the active movie and TV pipeline.

    Args:
        dry_run: Print planned actions without making network or filesystem changes.
        force: Replace existing source files when true.

    Returns:
        Number of files downloaded (zero during a dry run).

    Raises:
        HTTPError: A dataset URL returned an unsuccessful response.
        URLError: A network request failed.
        OSError: A local file operation failed.
    """
    downloaded = 0
    for key in ("basics", "ratings", "episodes"):
        destination = IMDB_FILES[key]
        url = f"{BASE_URL}/{destination.name}"
        if dry_run:
            status = "would replace" if destination.exists() and force else (
                "would skip (already exists)" if destination.exists() else "would download"
            )
            LOG.info("DRY RUN: %s %s from %s", status, destination, url)
            continue
        if download_file(url, destination, force=force):
            downloaded += 1
    return downloaded


def main() -> int:
    """Parse command-line options and run the data download workflow.

    Args:
        None.

    Returns:
        Process exit code: zero on success, one on a download failure.

    Raises:
        None. Download failures are logged and converted to an exit status.
    """
    parser = argparse.ArgumentParser(
        description="Download official IMDb TSV datasets used by CineAnalytics 360."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="List planned dataset actions without network or filesystem changes.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Replace dataset files that already exist.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        count = run_downloads(dry_run=args.dry_run, force=args.force)
        if args.dry_run:
            LOG.info("Dry run complete; no files were downloaded.")
        else:
            LOG.info("Download complete; %d file(s) downloaded.", count)
        return 0
    except (HTTPError, URLError, OSError):
        LOG.error("IMDb dataset download did not complete.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
