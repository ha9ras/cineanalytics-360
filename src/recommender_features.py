"""Train-only representation fitting and vectorized 10-seed feature extraction."""

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize

log = logging.getLogger("recommender.features")

FEATURE_NAMES = [
    "svd_rat_centroid_dot", "svd_rat_mean_sim", "svd_rat_max_sim", "svd_rat_top3_sim", "svd_rat_min_sim", "svd_rat_std_sim",
    "svd_pos_centroid_dot", "svd_pos_mean_sim", "svd_pos_max_sim", "svd_pos_top3_sim", "svd_pos_min_sim", "svd_pos_std_sim",
    "content_mean_sim", "content_max_sim", "content_top3_sim",
    "genre_overlap_mean", "genre_overlap_max",
    "year_diff_abs", "year_zscore",
    "item_like_rate", "item_mean_rating", "item_std_rating", "item_log_count", "item_pos_bias",
    "imdb_rating", "imdb_log_votes", "imdb_runtime", "release_year",
    "seed_mean_like_rate", "seed_std_like_rate", "seed_mean_rating", "seed_std_rating",
    "seed_mean_log_count", "seed_mean_pos_bias",
    "cand_minus_seed_rating", "cand_minus_seed_like_rate", "cand_minus_seed_pos_bias", "cand_minus_seed_pop",
]


def fit_train_representations(
    train_ratings: pd.DataFrame,
    catalog_df: pd.DataFrame,
    n_components: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit all collaborative, content, genre, and Bayesian item priors ONLY on train users.

    Args:
        train_ratings: Ratings rows belonging strictly to train users.
        catalog_df: Catalog DataFrame aligned to item_idx 0..N-1.
        n_components: Latent dimension for collaborative SVD embeddings.
        seed: Random seed for TruncatedSVD.

    Returns:
        Dictionary containing dense float32 embeddings, sparse TF-IDF, and item priors.
    """
    n_items = len(catalog_df)
    log.info("Fitting train-only representations (n_items=%d, svd_dim=%d)...", n_items, n_components)

    uniq_users, u_codes = np.unique(train_ratings["userId"].to_numpy(), return_inverse=True)
    n_users = len(uniq_users)
    items = train_ratings["item_idx"].to_numpy()
    r_vals = train_ratings["rating"].to_numpy(dtype=np.float32)
    liked_vals = train_ratings["liked"].to_numpy(dtype=np.float32)

    user_sums = np.bincount(u_codes, weights=r_vals, minlength=n_users)
    user_cnts = np.bincount(u_codes, minlength=n_users)
    user_means = (user_sums / np.maximum(user_cnts, 1)).astype(np.float32)
    r_centered = r_vals - user_means[u_codes]

    nz_rat = r_centered != 0
    mat_rat = sparse.csr_matrix(
        (r_centered[nz_rat], (items[nz_rat], u_codes[nz_rat])),
        shape=(n_items, n_users),
        dtype=np.float32,
    )
    svd_rat = TruncatedSVD(n_components=n_components, random_state=seed)
    v_rat = normalize(svd_rat.fit_transform(mat_rat), norm="l2").astype(np.float32)

    pos_mask = liked_vals > 0.5
    mat_pos = sparse.csr_matrix(
        (np.ones(int(pos_mask.sum()), dtype=np.float32), (items[pos_mask], u_codes[pos_mask])),
        shape=(n_items, n_users),
        dtype=np.float32,
    )
    mat_pos_tfidf = TfidfTransformer(norm=None, use_idf=True, sublinear_tf=False).fit_transform(mat_pos)
    svd_pos = TruncatedSVD(n_components=n_components, random_state=seed)
    v_pos = normalize(svd_pos.fit_transform(mat_pos_tfidf), norm="l2").astype(np.float32)

    item_cnt = np.bincount(items, minlength=n_items).astype(np.float32)
    item_pos_cnt = np.bincount(items, weights=liked_vals, minlength=n_items).astype(np.float32)
    item_r_sum = np.bincount(items, weights=r_vals, minlength=n_items).astype(np.float32)
    item_r2_sum = np.bincount(items, weights=r_vals * r_vals, minlength=n_items).astype(np.float32)
    item_bias_sum = np.bincount(items, weights=r_centered, minlength=n_items).astype(np.float32)

    global_like = float(liked_vals.mean())
    global_mean = float(r_vals.mean())
    global_std = float(r_vals.std())
    m = 10.0

    item_like_rate = ((item_pos_cnt + m * global_like) / (item_cnt + m)).astype(np.float32)
    item_mean_rating = ((item_r_sum + m * global_mean) / (item_cnt + m)).astype(np.float32)
    raw_var = np.maximum(0.0, (item_r2_sum / np.maximum(item_cnt, 1.0)) - (item_r_sum / np.maximum(item_cnt, 1.0)) ** 2)
    raw_std = np.sqrt(raw_var)
    item_std_rating = ((item_cnt * raw_std + m * global_std) / (item_cnt + m)).astype(np.float32)
    item_log_count = np.log1p(item_cnt).astype(np.float32)
    item_pos_bias = (item_bias_sum / (item_cnt + m)).astype(np.float32)

    decade = ((catalog_df["release_year"] // 10).astype(int) * 10).astype(str) + "s"
    docs = (
        catalog_df["clean_title"].fillna("")
        + " "
        + catalog_df["genres"].str.replace("|", " ", regex=False)
        + " "
        + catalog_df["top_tags"].fillna("")
        + " "
        + decade
    )
    tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words="english", dtype=np.float32)
    c_mat = tfidf.fit_transform(docs).tocsr()

    genre_lists = catalog_df["genres"].str.split("|")
    all_genres = sorted({g for gl in genre_lists for g in gl if g and g != "(no genres listed)"})
    g_map = {g: idx for idx, g in enumerate(all_genres)}
    g_raw = np.zeros((n_items, len(all_genres)), dtype=np.float32)
    for row_idx, gl in enumerate(genre_lists):
        for g in gl:
            if g in g_map:
                g_raw[row_idx, g_map[g]] = 1.0
    g_mat = normalize(g_raw, norm="l2").astype(np.float32)

    return {
        "v_rat": v_rat,
        "v_pos": v_pos,
        "c_mat": c_mat,
        "g_mat": g_mat,
        "item_like_rate": item_like_rate,
        "item_mean_rating": item_mean_rating,
        "item_std_rating": item_std_rating,
        "item_log_count": item_log_count,
        "item_pos_bias": item_pos_bias,
        "release_year": catalog_df["release_year"].to_numpy(dtype=np.float32),
        "imdb_rating": catalog_df["imdb_rating"].to_numpy(dtype=np.float32),
        "imdb_log_votes": catalog_df["imdb_log_votes"].to_numpy(dtype=np.float32),
        "imdb_runtime": catalog_df["imdb_runtime"].to_numpy(dtype=np.float32),
    }


def _sim_stats(sim_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean, max, top-3 mean, min, and std across 10 seed columns."""
    mean_s = sim_mat.mean(axis=1)
    max_s = sim_mat.max(axis=1)
    min_s = sim_mat.min(axis=1)
    std_s = sim_mat.std(axis=1)
    top3_s = np.partition(sim_mat, -3, axis=1)[:, -3:].mean(axis=1)
    return mean_s, max_s, top3_s, min_s, std_s


def extract_pair_features(
    seed_indices: np.ndarray,
    cand_indices: np.ndarray,
    reps: dict[str, Any],
    chunk_size: int = 50000,
) -> np.ndarray:
    """Compute 38 vectorized features for (10-seed-set, candidate) pairs.

    Args:
        seed_indices: Array of shape (M, 10) with integer item_idx seeds.
        cand_indices: Array of shape (M,) with integer candidate item_idx values.
        reps: Representation dictionary from fit_train_representations().
        chunk_size: Row batch size to bound peak memory usage.

    Returns:
        Float32 feature matrix of shape (M, 38).
    """
    m = len(cand_indices)
    out = np.empty((m, len(FEATURE_NAMES)), dtype=np.float32)

    v_rat = reps["v_rat"]
    v_pos = reps["v_pos"]
    c_mat = reps["c_mat"]
    g_mat = reps["g_mat"]

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        s_idx = seed_indices[start:end]
        c_idx = cand_indices[start:end]
        b = end - start

        cand_vr = v_rat[c_idx]
        sim_vr = np.empty((b, 10), dtype=np.float32)
        centroid_vr = np.zeros_like(cand_vr)
        for k in range(10):
            sk = v_rat[s_idx[:, k]]
            sim_vr[:, k] = np.einsum("ij,ij->i", sk, cand_vr)
            centroid_vr += sk
        centroid_vr /= np.maximum(np.linalg.norm(centroid_vr, axis=1, keepdims=True), 1e-8)
        cent_dot_vr = np.einsum("ij,ij->i", centroid_vr, cand_vr)
        mean_vr, max_vr, top3_vr, min_vr, std_vr = _sim_stats(sim_vr)

        cand_vp = v_pos[c_idx]
        sim_vp = np.empty((b, 10), dtype=np.float32)
        centroid_vp = np.zeros_like(cand_vp)
        for k in range(10):
            sk = v_pos[s_idx[:, k]]
            sim_vp[:, k] = np.einsum("ij,ij->i", sk, cand_vp)
            centroid_vp += sk
        centroid_vp /= np.maximum(np.linalg.norm(centroid_vp, axis=1, keepdims=True), 1e-8)
        cent_dot_vp = np.einsum("ij,ij->i", centroid_vp, cand_vp)
        mean_vp, max_vp, top3_vp, min_vp, std_vp = _sim_stats(sim_vp)

        cand_c = c_mat[c_idx]
        sim_c = np.empty((b, 10), dtype=np.float32)
        cand_g = g_mat[c_idx]
        sim_g = np.empty((b, 10), dtype=np.float32)
        for k in range(10):
            sim_c[:, k] = np.asarray(c_mat[s_idx[:, k]].multiply(cand_c).sum(axis=1)).ravel()
            sim_g[:, k] = np.einsum("ij,ij->i", g_mat[s_idx[:, k]], cand_g)
        mean_c, max_c, top3_c, _, _ = _sim_stats(sim_c)
        mean_g = sim_g.mean(axis=1)
        max_g = sim_g.max(axis=1)

        seed_years = reps["release_year"][s_idx]
        cand_year = reps["release_year"][c_idx]
        year_diff = np.abs(cand_year - seed_years.mean(axis=1))
        year_z = year_diff / (seed_years.std(axis=1) + 2.0)

        c_like = reps["item_like_rate"][c_idx]
        c_mean = reps["item_mean_rating"][c_idx]
        c_std = reps["item_std_rating"][c_idx]
        c_lcnt = reps["item_log_count"][c_idx]
        c_bias = reps["item_pos_bias"][c_idx]

        s_like = reps["item_like_rate"][s_idx]
        s_mean = reps["item_mean_rating"][s_idx]
        s_lcnt = reps["item_log_count"][s_idx]
        s_bias = reps["item_pos_bias"][s_idx]

        s_like_mean = s_like.mean(axis=1)
        s_like_std = s_like.std(axis=1)
        s_rat_mean = s_mean.mean(axis=1)
        s_rat_std = s_mean.std(axis=1)
        s_lcnt_mean = s_lcnt.mean(axis=1)
        s_bias_mean = s_bias.mean(axis=1)

        out[start:end] = np.column_stack(
            [
                cent_dot_vr, mean_vr, max_vr, top3_vr, min_vr, std_vr,
                cent_dot_vp, mean_vp, max_vp, top3_vp, min_vp, std_vp,
                mean_c, max_c, top3_c,
                mean_g, max_g,
                year_diff, year_z,
                c_like, c_mean, c_std, c_lcnt, c_bias,
                reps["imdb_rating"][c_idx], reps["imdb_log_votes"][c_idx],
                reps["imdb_runtime"][c_idx], cand_year,
                s_like_mean, s_like_std, s_rat_mean, s_rat_std, s_lcnt_mean, s_bias_mean,
                c_mean - s_rat_mean, c_like - s_like_mean, c_bias - s_bias_mean, c_lcnt - s_lcnt_mean,
            ]
        )
    return out
