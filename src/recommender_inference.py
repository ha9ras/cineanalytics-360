"""Fast vectorized inference engine for the 10-movie AI recommender."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pipeline.config import RECOMMENDER_MODEL_DIR
from src.recommender_features import extract_pair_features

log = logging.getLogger("recommender.inference")


def load_recommender_artifacts(
    model_dir: Path = RECOMMENDER_MODEL_DIR,
) -> dict[str, Any]:
    """Load trained recommender bundle, representations, catalog, and metrics.

    Args:
        model_dir: Directory containing persisted recommender artifacts.

    Returns:
        Dictionary with bundle, reps, catalog, id_to_idx, and metrics.

    Raises:
        FileNotFoundError: If any required artifact file is missing.
    """
    required = ["model_bundle.joblib", "representations.joblib", "catalog.parquet", "metrics.json"]
    missing = [name for name in required if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing recommender artifacts in {model_dir}: {', '.join(missing)}. "
            "Run `python src/recommender_train.py` first."
        )

    bundle = joblib.load(model_dir / "model_bundle.joblib")
    reps = joblib.load(model_dir / "representations.joblib")
    catalog = pd.read_parquet(model_dir / "catalog.parquet")
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    id_to_idx = dict(zip(catalog["movieId"].to_numpy(), catalog["item_idx"].to_numpy()))

    return {
        "bundle": bundle,
        "reps": reps,
        "catalog": catalog,
        "id_to_idx": id_to_idx,
        "metrics": metrics,
    }


def _predict_probs(bundle: dict[str, Any], features: np.ndarray) -> np.ndarray:
    """Predict positive class probabilities for single or ensemble model bundles."""
    if bundle["type"] == "single":
        return bundle["model"].predict_proba(features)[:, 1].astype(np.float32)

    weights = bundle["weights"]
    models = bundle["models"]
    if isinstance(weights, dict):
        probs = sum(
            float(weights[key]) * model.predict_proba(features)[:, 1]
            for key, model in models.items()
            if float(weights.get(key, 0.0)) > 0.0
        )
        return np.asarray(probs, dtype=np.float32)

    w_hgb, w_mlp, w_lr = weights
    probs = (
        w_hgb * models["hgb"].predict_proba(features)[:, 1]
        + w_mlp * models["mlp"].predict_proba(features)[:, 1]
        + w_lr * models["lr"].predict_proba(features)[:, 1]
    )
    return probs.astype(np.float32)


def _explain_recommendations(
    seed_indices: np.ndarray,
    rec_indices: np.ndarray,
    reps: dict[str, Any],
    idx_to_title: dict[int, str],
    top_reasons: int = 2,
) -> list[str]:
    """Identify the top seed titles driving each recommended movie."""
    v_rat = reps["v_rat"]
    v_pos = reps["v_pos"]
    c_mat = reps["c_mat"]

    sim_vr = v_rat[rec_indices] @ v_rat[seed_indices].T
    sim_vp = v_pos[rec_indices] @ v_pos[seed_indices].T
    sim_c = np.asarray(c_mat[rec_indices].dot(c_mat[seed_indices].T).todense(), dtype=np.float32)
    combined = 0.50 * sim_vr + 0.30 * sim_vp + 0.20 * sim_c

    explanations: list[str] = []
    for row_idx in range(len(rec_indices)):
        best_pos = np.argsort(-combined[row_idx])[:top_reasons]
        titles = [idx_to_title[int(seed_indices[p])] for p in best_pos]
        explanations.append(", ".join(titles))
    return explanations


def recommend_from_10_movies(
    selected_movie_ids: list[int],
    artifacts: dict[str, Any] | None = None,
    top_n: int = 10,
    discovery_weight: float = 0.35,
) -> pd.DataFrame:
    """Recommend top-N unseen movies given exactly 10 liked MovieLens movieIds.

    Args:
        selected_movie_ids: Exactly 10 unique MovieLens movieId integers.
        artifacts: Pre-loaded artifact dict from load_recommender_artifacts().
        top_n: Number of recommendations to return (between 1 and 50).
        discovery_weight: Blend weight in [0, 1] balancing AI like probability vs.
            collaborative/content taste similarity to the 10 seeds.

    Returns:
        Ranked DataFrame of recommendations with like_prob, taste_match, final_score,
        and because_you_liked explanations.

    Raises:
        ValueError: If fewer or more than 10 unique known movies are provided.
    """
    if len(selected_movie_ids) != 10:
        raise ValueError(f"Please select exactly 10 movies (received {len(selected_movie_ids)}).")
    if len(set(selected_movie_ids)) != 10:
        raise ValueError("All 10 selected movies must be unique.")
    if not 1 <= top_n <= 50:
        raise ValueError("top_n must be between 1 and 50.")
    if not 0.0 <= discovery_weight <= 1.0:
        raise ValueError("discovery_weight must be between 0.0 and 1.0.")

    artifacts = artifacts or load_recommender_artifacts()
    id_to_idx = artifacts["id_to_idx"]
    unknown = [mid for mid in selected_movie_ids if mid not in id_to_idx]
    if unknown:
        raise ValueError(f"Unknown movieId(s) not in catalog: {unknown}")

    catalog = artifacts["catalog"]
    reps = artifacts["reps"]
    bundle = artifacts["bundle"]
    threshold = float(bundle["threshold"])

    seed_indices = np.array([id_to_idx[mid] for mid in selected_movie_ids], dtype=np.int32)
    seed_set = set(seed_indices.tolist())
    cand_indices = np.array([i for i in range(len(catalog)) if i not in seed_set], dtype=np.int32)
    seed_matrix = np.broadcast_to(seed_indices, (len(cand_indices), 10))

    features = extract_pair_features(seed_matrix, cand_indices, reps, chunk_size=20000)
    like_prob = _predict_probs(bundle, features)

    # Feature 0: svd_rat_centroid_dot, 6: svd_pos_centroid_dot, 14: content_top3_sim
    raw_taste = 0.45 * features[:, 0] + 0.35 * features[:, 6] + 0.20 * features[:, 14]
    taste_match = np.clip((raw_taste + 0.15) / 0.85, 0.0, 1.0)
    final_score = (1.0 - discovery_weight) * like_prob + discovery_weight * taste_match

    order = np.argsort(-final_score)[:top_n]
    top_cand_indices = cand_indices[order]
    idx_to_title = dict(zip(catalog["item_idx"].to_numpy(), catalog["display_label"].to_numpy()))
    reasons = _explain_recommendations(seed_indices, top_cand_indices, reps, idx_to_title)

    recs = catalog.iloc[top_cand_indices][
        ["movieId", "tconst", "display_label", "clean_title", "release_year", "genres", "imdb_rating"]
    ].copy().reset_index(drop=True)
    recs["like_prob"] = np.round(like_prob[order].astype(float), 4)
    recs["predicted_like"] = (like_prob[order] >= threshold).astype(int)
    recs["taste_match"] = np.round(taste_match[order].astype(float), 4)
    recs["final_score"] = np.round(final_score[order].astype(float), 4)
    recs["because_you_liked"] = reasons
    return recs
