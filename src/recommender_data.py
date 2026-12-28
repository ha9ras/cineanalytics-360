"""MovieLens 32M catalog loading, IMDb metadata join, and user-disjoint splitting."""

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("recommender.data")

YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
ARTICLE_RE = re.compile(
    r"^(.*?),\s*(The|A|An|Le|La|Les|L'|Il|El|Los|Las|Der|Die|Das)\s*$",
    re.IGNORECASE,
)
TRAILING_PARENS_RE = re.compile(r"^(.*?)(\s*(?:\([^()]+\)\s*)+)$")


def _extract_year(title: str) -> float:
    """Extract 4-digit release year from MovieLens title string."""
    match = YEAR_RE.search(str(title))
    return float(match.group(1)) if match else np.nan


def _restore_article(segment: str) -> str:
    """Move a trailing inverted article (e.g. 'Matrix, The') to the front ('The Matrix')."""
    text = segment.strip()
    match = ARTICLE_RE.match(text)
    if not match:
        return text
    base, article = match.group(1).strip(), match.group(2).strip()
    if article.endswith("'"):
        return f"{article}{base}"
    return f"{article} {base}"


def _normalize_title(raw_title: str) -> str:
    """Strip release year and restore inverted leading articles in main and alternate titles."""
    no_year = YEAR_RE.sub("", str(raw_title)).strip()

    def _fix_paren(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner.lower().startswith("a.k.a."):
            return f"({inner})"
        return f"({_restore_article(inner)})"

    fixed_parens = re.sub(r"\(([^()]+)\)", _fix_paren, no_year)
    trailing = TRAILING_PARENS_RE.match(fixed_parens)
    if trailing:
        main_part, parens_part = trailing.group(1), trailing.group(2)
        return f"{_restore_article(main_part)} {parens_part.strip()}".strip()
    return _restore_article(fixed_parens)


def load_movielens_catalog(
    movielens_dir: Path,
    gold_movies_dir: Path,
    min_ratings: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens 32M catalog joined with IMDb Gold metadata and filtered ratings.

    Args:
        movielens_dir: Directory containing ratings.csv, movies.csv, links.csv, tags.csv.
        gold_movies_dir: Path to PySpark Gold movie_analysis Parquet directory.
        min_ratings: Minimum MovieLens rating count required for a movie to enter catalog.

    Returns:
        Tuple of (catalog_df indexed by item_idx 0..N-1, filtered ratings_df).
    """
    log.info("Loading MovieLens CSVs from %s ...", movielens_dir)
    movies = pd.read_csv(movielens_dir / "movies.csv")
    links = pd.read_csv(
        movielens_dir / "links.csv",
        dtype={"movieId": "int32", "imdbId": "str"},
        usecols=["movieId", "imdbId"],
    )
    ratings = pd.read_csv(
        movielens_dir / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"},
        usecols=["userId", "movieId", "rating", "timestamp"],
    )
    tags = pd.read_csv(
        movielens_dir / "tags.csv",
        dtype={"movieId": "int32", "tag": "str"},
        usecols=["movieId", "tag"],
    )

    counts = ratings.groupby("movieId").size()
    valid_ids = counts[counts >= min_ratings].index
    log.info("Movies with >= %d ratings: %d (out of %d)", min_ratings, len(valid_ids), len(movies))

    catalog = movies[movies["movieId"].isin(valid_ids)].copy()
    catalog["release_year"] = catalog["title"].map(_extract_year)
    catalog["clean_title"] = catalog["title"].map(_normalize_title)
    catalog["genres"] = catalog["genres"].fillna("(no genres listed)")

    links = links.dropna(subset=["imdbId"]).copy()
    links["tconst"] = "tt" + links["imdbId"].str.strip().str.zfill(7)
    catalog = catalog.merge(links[["movieId", "tconst"]], on="movieId", how="left")

    tags = tags.dropna(subset=["tag"])
    tags = tags[tags["movieId"].isin(valid_ids)].copy()
    tags["tag_norm"] = tags["tag"].str.strip().str.lower()
    top_tags = (
        tags.groupby(["movieId", "tag_norm"])
        .size()
        .reset_index(name="n")
        .sort_values(["movieId", "n"], ascending=[True, False])
        .groupby("movieId")
        .head(12)
        .groupby("movieId")["tag_norm"]
        .apply(lambda s: " ".join(s))
        .rename("top_tags")
    )
    catalog = catalog.merge(top_tags, on="movieId", how="left")
    catalog["top_tags"] = catalog["top_tags"].fillna("")

    if gold_movies_dir.exists():
        gold = pd.read_parquet(
            gold_movies_dir,
            columns=["tconst", "averageRating", "log_votes", "runtimeMinutes"],
        ).drop_duplicates("tconst")
        gold = gold.rename(
            columns={
                "averageRating": "imdb_rating",
                "log_votes": "imdb_log_votes",
                "runtimeMinutes": "imdb_runtime",
            }
        )
        catalog = catalog.merge(gold, on="tconst", how="left")
    else:
        catalog["imdb_rating"] = np.nan
        catalog["imdb_log_votes"] = np.nan
        catalog["imdb_runtime"] = np.nan

    for col, default in [
        ("release_year", 2000.0),
        ("imdb_rating", 6.5),
        ("imdb_log_votes", 7.5),
        ("imdb_runtime", 105.0),
    ]:
        med = catalog[col].median()
        catalog[col] = catalog[col].fillna(default if pd.isna(med) else med).astype(np.float32)

    catalog = catalog.sort_values("movieId").reset_index(drop=True)
    catalog["item_idx"] = np.arange(len(catalog), dtype=np.int32)
    catalog["display_label"] = catalog.apply(
        lambda r: f"{r['clean_title']} ({int(r['release_year'])})"
        if pd.notna(r["release_year"])
        else str(r["title"]),
        axis=1,
    )

    id_to_idx = dict(zip(catalog["movieId"].to_numpy(), catalog["item_idx"].to_numpy()))
    ratings = ratings[ratings["movieId"].isin(id_to_idx)].copy()
    ratings["item_idx"] = ratings["movieId"].map(id_to_idx).astype(np.int32)
    ratings["liked"] = (ratings["rating"] >= 3.5).astype(np.int8)
    log.info("Catalog ready: %d movies | Filtered ratings: %s", len(catalog), f"{len(ratings):,}")
    return catalog, ratings


def build_user_splits(
    ratings_df: pd.DataFrame,
    max_users: int = 30000,
    min_likes: int = 15,
    min_total: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select eligible users and split them 70/15/15 into disjoint Train/Val/Test cohorts.

    Args:
        ratings_df: Filtered MovieLens ratings with userId and liked columns.
        max_users: Maximum total users sampled across all splits.
        min_likes: Minimum liked movies required per user (10 seeds + >=5 positives).
        min_total: Minimum total ratings required per user.
        seed: Random seed for reproducible user sampling and splitting.

    Returns:
        Tuple of (train_users, val_users, test_users) numpy arrays.
    """
    stats = ratings_df.groupby("userId")["liked"].agg(total="count", likes="sum")
    eligible = stats[(stats["likes"] >= min_likes) & (stats["total"] >= min_total)].index.to_numpy()
    rng = np.random.default_rng(seed)
    if len(eligible) > max_users:
        eligible = rng.choice(eligible, size=max_users, replace=False)
    else:
        eligible = eligible.copy()
    rng.shuffle(eligible)

    n = len(eligible)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_u = eligible[:n_train]
    val_u = eligible[n_train : n_train + n_val]
    test_u = eligible[n_train + n_val :]
    log.info(
        "User splits (disjoint) — Train: %d | Val: %d | Test: %d",
        len(train_u),
        len(val_u),
        len(test_u),
    )
    return train_u, val_u, test_u


def sample_user_examples(
    ratings_df: pd.DataFrame,
    user_ids: np.ndarray,
    max_candidates_per_user: int = 40,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (10-seed-set, candidate, label, user_id) examples for a cohort of users.

    Args:
        ratings_df: Filtered MovieLens ratings DataFrame.
        user_ids: Disjoint array of user IDs for this split.
        max_candidates_per_user: Maximum labeled candidate movies sampled per user.
        seed: Random seed for seed and candidate sampling.

    Returns:
        Tuple of (seed_matrix [M,10], cand_items [M], labels [M], row_users [M]).
    """
    rng = np.random.default_rng(seed)
    sub = ratings_df[ratings_df["userId"].isin(user_ids)]
    sub_sorted = sub.sort_values(["userId", "timestamp"])

    u_arr = sub_sorted["userId"].to_numpy()
    i_arr = sub_sorted["item_idx"].to_numpy()
    y_arr = sub_sorted["liked"].to_numpy()

    split_pts = np.flatnonzero(np.diff(u_arr)) + 1
    starts = np.concatenate(([0], split_pts))
    ends = np.concatenate((split_pts, [len(u_arr)]))

    seed_blocks: list[np.ndarray] = []
    cand_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    user_blocks: list[np.ndarray] = []

    for s, e in zip(starts, ends):
        uid = u_arr[s]
        u_items = i_arr[s:e]
        u_likes = y_arr[s:e]
        pos_mask = u_likes == 1
        pos_items = u_items[pos_mask]
        if len(pos_items) < 11:
            continue

        chosen_seeds = rng.choice(pos_items, size=10, replace=False)
        seed_set = set(chosen_seeds.tolist())
        keep_mask = np.array([it not in seed_set for it in u_items], dtype=bool)
        rem_items = u_items[keep_mask]
        rem_likes = u_likes[keep_mask]
        if len(rem_items) == 0:
            continue

        if len(rem_items) > max_candidates_per_user:
            sel = rng.choice(len(rem_items), size=max_candidates_per_user, replace=False)
            rem_items = rem_items[sel]
            rem_likes = rem_likes[sel]

        k = len(rem_items)
        seed_blocks.append(np.broadcast_to(chosen_seeds, (k, 10)).copy())
        cand_blocks.append(rem_items)
        label_blocks.append(rem_likes)
        user_blocks.append(np.full(k, uid, dtype=np.int32))

    return (
        np.vstack(seed_blocks),
        np.concatenate(cand_blocks),
        np.concatenate(label_blocks),
        np.concatenate(user_blocks),
    )
