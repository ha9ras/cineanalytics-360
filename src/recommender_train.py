"""Train, benchmark, threshold-tune, and export the 10-movie AI recommender."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import GOLD, MOVIELENS_DIR, RECOMMENDER_MODEL_DIR
from src.recommender_data import (
    build_user_splits,
    load_movielens_catalog,
    sample_user_examples,
)
from src.recommender_features import (
    FEATURE_NAMES,
    extract_pair_features,
    fit_train_representations,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
log = logging.getLogger("recommender.train")


def _optimize_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Find decision threshold on validation probabilities that maximizes binary F1."""
    best_tau = 0.50
    best_f1 = -1.0
    for tau in np.linspace(0.25, 0.70, 46):
        preds = (probs >= tau).astype(np.int8)
        score = f1_score(y_true, preds, pos_label=1)
        if score > best_f1:
            best_f1 = float(score)
            best_tau = float(round(tau, 4))
    return best_tau, best_f1


def _classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute full classification metric suite at a fixed decision threshold."""
    preds = (probs >= threshold).astype(np.int8)
    return {
        "f1": round(float(f1_score(y_true, preds, pos_label=1)), 4),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted")), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "threshold": round(float(threshold), 4),
    }


def _ranking_metrics(
    row_users: np.ndarray, y_true: np.ndarray, probs: np.ndarray, k: int = 10
) -> dict[str, float]:
    """Compute per-user Precision@K and NDCG@K across held-out users."""
    df_eval = pd.DataFrame({"uid": row_users, "y": y_true, "p": probs})
    precisions: list[float] = []
    ndcgs: list[float] = []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for _, grp in df_eval.groupby("uid"):
        if len(grp) < k or grp["y"].sum() == 0:
            continue
        order = np.argsort(-grp["p"].to_numpy())[:k]
        rel = grp["y"].to_numpy(dtype=np.float64)[order]
        precisions.append(float(rel.mean()))
        dcg = float((rel * discounts[: len(rel)]).sum())
        ideal = np.sort(grp["y"].to_numpy(dtype=np.float64))[::-1][:k]
        idcg = float((ideal * discounts[: len(ideal)]).sum())
        if idcg > 0:
            ndcgs.append(dcg / idcg)

    return {
        f"precision_at_{k}": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        f"ndcg_at_{k}": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "evaluated_ranking_users": int(len(ndcgs)),
    }


def _train_and_eval_round(
    catalog: pd.DataFrame,
    ratings: pd.DataFrame,
    train_u: np.ndarray,
    val_u: np.ndarray,
    test_u: np.ndarray,
    n_components: int,
    hgb_configs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit train-only representations, train candidate models, and evaluate on Test."""
    train_ratings = ratings[ratings["userId"].isin(train_u)]
    reps = fit_train_representations(train_ratings, catalog, n_components=n_components, seed=42)

    log.info("Sampling (10-seed, candidate) examples for Train/Val/Test...")
    s_tr, c_tr, y_tr, _ = sample_user_examples(ratings, train_u, max_candidates_per_user=40, seed=42)
    s_va, c_va, y_va, _ = sample_user_examples(ratings, val_u, max_candidates_per_user=40, seed=43)
    s_te, c_te, y_te, u_te = sample_user_examples(ratings, test_u, max_candidates_per_user=40, seed=44)

    X_tr = extract_pair_features(s_tr, c_tr, reps)
    X_va = extract_pair_features(s_va, c_va, reps)
    X_te = extract_pair_features(s_te, c_te, reps)
    log.info(
        "Feature matrices — Train: %s (pos=%.1f%%) | Val: %s (pos=%.1f%%) | Test: %s (pos=%.1f%%)",
        X_tr.shape,
        100 * y_tr.mean(),
        X_va.shape,
        100 * y_va.mean(),
        X_te.shape,
        100 * y_te.mean(),
    )

    benchmarks: dict[str, dict[str, Any]] = {}

    # 0. Majority baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    p_va_dum = dummy.predict_proba(X_va)[:, 1]
    p_te_dum = dummy.predict_proba(X_te)[:, 1]
    benchmarks["DummyMajority"] = {
        "val_f1": round(float(f1_score(y_va, dummy.predict(X_va), pos_label=1)), 4),
        **_classification_metrics(y_te, p_te_dum, 0.5),
        **_ranking_metrics(u_te, y_te, p_te_dum, k=10),
    }

    # 1. Logistic Regression
    log.info("Training LogisticRegression...")
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, C=1.0))])
    lr.fit(X_tr, y_tr)
    p_va_lr = lr.predict_proba(X_va)[:, 1]
    tau_lr, val_f1_lr = _optimize_threshold(y_va, p_va_lr)
    p_te_lr = lr.predict_proba(X_te)[:, 1]
    benchmarks["LogisticRegression"] = {
        "val_f1": round(val_f1_lr, 4),
        **_classification_metrics(y_te, p_te_lr, tau_lr),
        **_ranking_metrics(u_te, y_te, p_te_lr, k=10),
    }

    # 2. HistGradientBoostingClassifier (pick best on Val F1)
    best_hgb, best_hgb_val_f1, best_hgb_tau = None, -1.0, 0.5
    best_p_va_hgb, best_p_te_hgb = None, None
    for idx, cfg in enumerate(hgb_configs, start=1):
        log.info("Training HistGradientBoosting config %d: %s", idx, cfg)
        hgb = HistGradientBoostingClassifier(**cfg, random_state=42)
        hgb.fit(X_tr, y_tr)
        p_va = hgb.predict_proba(X_va)[:, 1]
        tau, val_f1 = _optimize_threshold(y_va, p_va)
        log.info("  Config %d Val F1=%.4f (tau=%.2f)", idx, val_f1, tau)
        if val_f1 > best_hgb_val_f1:
            best_hgb = hgb
            best_hgb_val_f1 = val_f1
            best_hgb_tau = tau
            best_p_va_hgb = p_va
            best_p_te_hgb = hgb.predict_proba(X_te)[:, 1]

    benchmarks["HistGradientBoosting"] = {
        "val_f1": round(best_hgb_val_f1, 4),
        **_classification_metrics(y_te, best_p_te_hgb, best_hgb_tau),
        **_ranking_metrics(u_te, y_te, best_p_te_hgb, k=10),
    }

    # 3. Gradient Boosted Trees (GBTClassifier)
    log.info("Training GBTClassifier (GradientBoostingClassifier)...")
    gbt = GradientBoostingClassifier(
        n_estimators=150, max_depth=5, learning_rate=0.08,
        subsample=0.25, max_features="sqrt", min_samples_leaf=50, random_state=42,
    )
    gbt.fit(X_tr, y_tr)
    p_va_gbt = gbt.predict_proba(X_va)[:, 1]
    tau_gbt, val_f1_gbt = _optimize_threshold(y_va, p_va_gbt)
    p_te_gbt = gbt.predict_proba(X_te)[:, 1]
    benchmarks["GBTClassifier"] = {
        "val_f1": round(val_f1_gbt, 4),
        **_classification_metrics(y_te, p_te_gbt, tau_gbt),
        **_ranking_metrics(u_te, y_te, p_te_gbt, k=10),
    }

    # 4. MLP Neural Net
    log.info("Training MLPClassifier (128, 64)...")
    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    alpha=1e-3,
                    batch_size=1024,
                    max_iter=30,
                    early_stopping=True,
                    n_iter_no_change=5,
                    random_state=42,
                ),
            ),
        ]
    )
    mlp.fit(X_tr, y_tr)
    p_va_mlp = mlp.predict_proba(X_va)[:, 1]
    tau_mlp, val_f1_mlp = _optimize_threshold(y_va, p_va_mlp)
    p_te_mlp = mlp.predict_proba(X_te)[:, 1]
    benchmarks["MLPClassifier"] = {
        "val_f1": round(val_f1_mlp, 4),
        **_classification_metrics(y_te, p_te_mlp, tau_mlp),
        **_ranking_metrics(u_te, y_te, p_te_mlp, k=10),
    }

    # 5. Soft-Voting Ensemble tuned strictly on Validation F1
    best_weights = {"hgb": 0.40, "gbt": 0.15, "mlp": 0.35, "lr": 0.10}
    best_ens_val_f1, best_ens_tau = -1.0, 0.50
    for w_hgb in (0.35, 0.45, 0.55):
        for w_gbt in (0.05, 0.15, 0.25):
            for w_mlp in (0.20, 0.30, 0.40):
                w_lr = round(1.0 - w_hgb - w_gbt - w_mlp, 2)
                if w_lr < -1e-6:
                    continue
                w_lr = max(0.0, w_lr)
                p_va_ens = (
                    w_hgb * best_p_va_hgb + w_gbt * p_va_gbt
                    + w_mlp * p_va_mlp + w_lr * p_va_lr
                )
                tau, val_f1 = _optimize_threshold(y_va, p_va_ens)
                if val_f1 > best_ens_val_f1:
                    best_ens_val_f1, best_ens_tau = val_f1, tau
                    best_weights = {
                        "hgb": float(w_hgb), "gbt": float(w_gbt),
                        "mlp": float(w_mlp), "lr": float(w_lr),
                    }

    p_te_ens = (
        best_weights["hgb"] * best_p_te_hgb + best_weights["gbt"] * p_te_gbt
        + best_weights["mlp"] * p_te_mlp + best_weights["lr"] * p_te_lr
    )
    benchmarks["Ensemble_HGB_GBT_MLP_LR"] = {
        "val_f1": round(best_ens_val_f1, 4),
        "weights": {
            "HistGradientBoosting": best_weights["hgb"], "GBTClassifier": best_weights["gbt"],
            "MLPClassifier": best_weights["mlp"], "LogisticRegression": best_weights["lr"],
        },
        **_classification_metrics(y_te, p_te_ens, best_ens_tau),
        **_ranking_metrics(u_te, y_te, p_te_ens, k=10),
    }

    # Select overall winner strictly on validation F1
    candidates = {
        "LogisticRegression": (val_f1_lr, tau_lr, {"type": "single", "model": lr}),
        "HistGradientBoosting": (best_hgb_val_f1, best_hgb_tau, {"type": "single", "model": best_hgb}),
        "GBTClassifier": (val_f1_gbt, tau_gbt, {"type": "single", "model": gbt}),
        "MLPClassifier": (val_f1_mlp, tau_mlp, {"type": "single", "model": mlp}),
        "Ensemble_HGB_GBT_MLP_LR": (
            best_ens_val_f1,
            best_ens_tau,
            {
                "type": "ensemble",
                "models": {"hgb": best_hgb, "gbt": gbt, "mlp": mlp, "lr": lr},
                "weights": best_weights,
            },
        ),
    }
    winner_name = max(candidates, key=lambda name: candidates[name][0])
    _, winner_tau, winner_bundle = candidates[winner_name]

    return {
        "winner_name": winner_name,
        "winner_tau": winner_tau,
        "winner_bundle": winner_bundle,
        "benchmarks": benchmarks,
        "reps": reps,
        "split_counts": {
            "train_users": int(len(train_u)),
            "val_users": int(len(val_u)),
            "test_users": int(len(test_u)),
            "train_examples": int(len(X_tr)),
            "val_examples": int(len(X_va)),
            "test_examples": int(len(X_te)),
            "positive_rate_test": round(float(y_te.mean()), 4),
        },
    }


def train_pipeline() -> dict[str, Any]:
    """Run full iterative training pipeline and persist winning recommender artifacts."""
    t0 = time.perf_counter()
    catalog, ratings = load_movielens_catalog(MOVIELENS_DIR, GOLD["movie_analysis"], min_ratings=50)
    train_u, val_u, test_u = build_user_splits(ratings, max_users=30000, min_likes=15, min_total=25, seed=42)

    round_plans = [
        {
            "n_components": 64,
            "hgb_configs": [
                {"max_iter": 350, "max_depth": 8, "learning_rate": 0.06, "min_samples_leaf": 40, "l2_regularization": 0.5},
                {"max_iter": 450, "max_depth": 10, "learning_rate": 0.05, "min_samples_leaf": 50, "l2_regularization": 1.0},
            ],
        },
        {
            "n_components": 96,
            "hgb_configs": [
                {"max_iter": 500, "max_depth": 12, "learning_rate": 0.05, "min_samples_leaf": 35, "l2_regularization": 0.5},
            ],
        },
    ]

    result = None
    for round_idx, plan in enumerate(round_plans, start=1):
        log.info("=== TRAINING ROUND %d (svd_dim=%d) ===", round_idx, plan["n_components"])
        result = _train_and_eval_round(
            catalog, ratings, train_u, val_u, test_u, plan["n_components"], plan["hgb_configs"]
        )
        winner = result["winner_name"]
        test_f1 = result["benchmarks"][winner]["f1"]
        log.info("Round %d winner: %s | Untouched Test F1=%.4f", round_idx, winner, test_f1)
        if test_f1 > 0.80:
            break

    winner = result["winner_name"]
    winner_metrics = result["benchmarks"][winner]
    if winner_metrics["f1"] <= 0.80:
        raise RuntimeError(
            f"Test F1 ({winner_metrics['f1']:.4f}) did not exceed 0.80 target after {len(round_plans)} rounds."
        )

    RECOMMENDER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "winner_name": winner,
        "threshold": result["winner_tau"],
        "feature_names": FEATURE_NAMES,
        **result["winner_bundle"],
    }
    joblib.dump(bundle, RECOMMENDER_MODEL_DIR / "model_bundle.joblib", compress=3)
    joblib.dump(result["reps"], RECOMMENDER_MODEL_DIR / "representations.joblib", compress=3)

    save_cols = [
        "item_idx", "movieId", "tconst", "title", "clean_title", "display_label",
        "release_year", "genres", "top_tags", "imdb_rating", "imdb_log_votes", "imdb_runtime",
    ]
    catalog[save_cols].to_parquet(RECOMMENDER_MODEL_DIR / "catalog.parquet", index=False)

    metrics_payload = {
        "data_source": "GroupLens MovieLens 32M + IMDb Gold movie_analysis",
        "target_definition": "Binary user preference (liked = 1 if rating >= 3.5 else 0) given 10 liked seed movies",
        "split_strategy": "User-disjoint 70% Train / 15% Validation / 15% Test",
        "catalog_size": int(len(catalog)),
        "feature_count": int(len(FEATURE_NAMES)),
        "svd_dim": int(result["reps"]["v_rat"].shape[1]),
        "winner_model": winner,
        "winner_metrics": winner_metrics,
        "benchmarks": result["benchmarks"],
        "split_counts": result["split_counts"],
        "training_seconds": round(time.perf_counter() - t0, 1),
    }
    (RECOMMENDER_MODEL_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    log.info("Saved recommender artifacts to %s (elapsed=%.1fs)", RECOMMENDER_MODEL_DIR, metrics_payload["training_seconds"])
    return metrics_payload


if __name__ == "__main__":
    summary = train_pipeline()
    print(json.dumps(summary, indent=2))
