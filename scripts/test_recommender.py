"""Automated quantitative and persona-based verification suite for the AI recommender."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import RECOMMENDER_MODEL_DIR
from src.recommender_inference import load_recommender_artifacts, recommend_from_10_movies


def _resolve_titles(catalog, queries: list[str]) -> list[int]:
    """Find best matching movieId for each substring title or display_label query."""
    ids: list[int] = []
    for q in queries:
        exact = catalog[
            (catalog["title"].str.lower() == q.lower())
            | (catalog["display_label"].str.lower() == q.lower())
        ]
        if not exact.empty:
            ids.append(int(exact.iloc[0]["movieId"]))
            continue
        partial = catalog[
            catalog["title"].str.contains(q, case=False, regex=False)
            | catalog["display_label"].str.contains(q, case=False, regex=False)
        ]
        if partial.empty:
            raise ValueError(f"Could not find test movie matching {q!r}")
        ids.append(int(partial.sort_values("imdb_log_votes", ascending=False).iloc[0]["movieId"]))
    return ids


def main() -> int:
    """Run all quantitative, personalization, latency, and input-validation assertions."""
    artifacts = load_recommender_artifacts(RECOMMENDER_MODEL_DIR)
    metrics = artifacts["metrics"]
    catalog = artifacts["catalog"]

    winner = metrics["winner_model"]
    winner_m = metrics["winner_metrics"]
    dummy_m = metrics["benchmarks"]["DummyMajority"]

    print(f"Winner Model: {winner}")
    print(f"Untouched Test F1: {winner_m['f1']:.4f} (Baseline Dummy F1: {dummy_m['f1']:.4f})")
    print(
        f"ROC-AUC: {winner_m['roc_auc']:.4f} | PR-AUC: {winner_m['pr_auc']:.4f} | "
        f"Precision@10: {winner_m['precision_at_10']:.4f} | NDCG@10: {winner_m['ndcg_at_10']:.4f}"
    )

    assert "GBTClassifier" in metrics["benchmarks"], "GBTClassifier missing from benchmarks"
    inverted_mask = catalog["display_label"].str.contains(r",\s*(?:The|A|An)\s*\(", regex=True, na=False)
    assert int(inverted_mask.sum()) == 0, f"Found {int(inverted_mask.sum())} inverted article titles"
    assert winner_m["f1"] > 0.80, f"Expected Test F1 > 0.80, got {winner_m['f1']}"
    assert winner_m["f1"] > dummy_m["f1"], "Winner must outperform majority dummy baseline"
    assert winner_m["roc_auc"] > 0.70, f"Expected ROC-AUC > 0.70, got {winner_m['roc_auc']}"

    personas = {
        "Sci-Fi Mind-Benders": [
            "Matrix, The (1999)", "Inception (2010)", "Interstellar (2014)",
            "Blade Runner (1982)", "Arrival (2016)", "Ex Machina (2015)",
            "Minority Report (2002)", "District 9 (2009)", "Eternal Sunshine of the Spotless Mind (2004)",
            "2001: A Space Odyssey (1968)",
        ],
        "Animated Classics": [
            "Toy Story (1995)", "Spirited Away (Sen to Chihiro no kamikakushi) (2001)",
            "WALL·E (2008)", "Up (2009)", "Finding Nemo (2003)",
            "Lion King, The (1994)", "Inside Out (2015)", "Coco (2017)",
            "Ratatouille (2007)", "Incredibles, The (2004)",
        ],
        "Crime & Thrillers": [
            "Godfather, The (1972)", "Goodfellas (1990)", "Pulp Fiction (1994)",
            "Seven (a.k.a. Se7en) (1995)", "Silence of the Lambs, The (1991)",
            "Departed, The (2006)", "No Country for Old Men (2007)",
            "Zodiac (2007)", "Heat (1995)", "Memento (2000)",
        ],
        "Horror & Suspense": [
            "Shining, The (1980)", "Exorcist, The (1973)", "Alien (1979)",
            "Thing, The (1982)", "Hereditary (2018)", "Get Out (2017)",
            "Conjuring, The (2013)", "It Follows (2014)", "Psycho (1960)",
            "The Witch (2015)",
        ],
    }

    persona_recs: dict[str, set[int]] = {}
    for name, titles in personas.items():
        seed_ids = _resolve_titles(catalog, titles)
        t0 = time.perf_counter()
        recs = recommend_from_10_movies(seed_ids, artifacts=artifacts, top_n=10, discovery_weight=0.35)
        elapsed = time.perf_counter() - t0
        assert len(recs) == 10, f"Expected 10 recs for {name}"
        assert elapsed < 3.0, f"Inference too slow ({elapsed:.2f}s) for {name}"
        rec_ids = set(recs["movieId"].tolist())
        assert not (rec_ids & set(seed_ids)), f"Overlap between seeds and recs in {name}"
        persona_recs[name] = rec_ids
        print(f"\n=== {name} (latency={elapsed:.2f}s) ===")
        for i, row in recs.iterrows():
            print(
                f"  {i+1:2d}. {row['display_label']} | Prob={row['like_prob']:.1%} | "
                f"Taste={row['taste_match']:.1%} | Because: {row['because_you_liked']}"
            )

    scifi_vs_anim = len(persona_recs["Sci-Fi Mind-Benders"] & persona_recs["Animated Classics"])
    scifi_vs_horror = len(persona_recs["Sci-Fi Mind-Benders"] & persona_recs["Horror & Suspense"])
    assert scifi_vs_anim <= 2, f"Too much overlap between Sci-Fi and Animation ({scifi_vs_anim})"
    assert scifi_vs_horror <= 3, f"Too much overlap between Sci-Fi and Horror ({scifi_vs_horror})"

    # Input guard validation tests
    sample_10 = _resolve_titles(catalog, personas["Sci-Fi Mind-Benders"])
    for bad_input, label in [(sample_10[:9], "9 movies"), (sample_10 + [sample_10[0]], "11 movies")]:
        try:
            recommend_from_10_movies(bad_input, artifacts=artifacts)
            raise AssertionError(f"Expected ValueError for {label}")
        except ValueError:
            pass

    print("\nALL RECOMMENDER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
