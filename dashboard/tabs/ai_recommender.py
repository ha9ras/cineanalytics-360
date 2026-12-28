"""Tab 5: 10-Movie AI Recommendation Engine powered by MovieLens 32M + IMDb Gold."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.config import PALETTE, RECOMMENDER_MODEL_DIR
from src.recommender_inference import load_recommender_artifacts, recommend_from_10_movies

PRESET_QUERIES = {
    "Sci-Fi Mind-Benders": [
        "Matrix, The (1999)", "Inception (2010)", "Interstellar (2014)",
        "Blade Runner (1982)", "Arrival (2016)", "Ex Machina (2015)",
        "Minority Report (2002)", "District 9 (2009)",
        "Eternal Sunshine of the Spotless Mind (2004)", "2001: A Space Odyssey (1968)",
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


@st.cache_resource(show_spinner="Loading 10-movie AI recommendation model...")
def _get_artifacts() -> dict:
    """Load and cache trained recommender artifacts across dashboard reruns."""
    return load_recommender_artifacts(RECOMMENDER_MODEL_DIR)


def _resolve_preset_ids(catalog: pd.DataFrame, queries: list[str]) -> list[int]:
    """Resolve preset title strings to unique catalog movieId integers."""
    ids: list[int] = []
    for query in queries:
        exact = catalog[catalog["title"].str.lower() == query.lower()]
        match = exact if not exact.empty else catalog[catalog["title"].str.contains(query, case=False, regex=False)]
        if not match.empty:
            best = match.sort_values("imdb_log_votes", ascending=False).iloc[0]
            ids.append(int(best["movieId"]))
    return ids


def render_tab(df: pd.DataFrame | None = None, filters: dict | None = None) -> None:
    """Render the interactive 10-movie AI recommendation tab.

    Args:
        df: Unused Gold movie frame kept for uniform tab signature.
        filters: Unused global sidebar filters kept for uniform tab signature.

    Returns:
        None.
    """
    st.subheader("AI Movie Recommendation Engine (10-Movie Taste Matcher)")
    st.caption(
        "Select 10 movies you like. A MovieLens 32M + IMDb ensemble predicts your likelihood of enjoying "
        "every other movie in the catalog and explains which of your 10 picks drove each match."
    )

    try:
        artifacts = _get_artifacts()
    except Exception as exc:
        st.error(f"Could not load AI recommender artifacts: {exc}")
        return

    metrics = artifacts["metrics"]
    winner = metrics["winner_metrics"]
    catalog = artifacts["catalog"].sort_values("imdb_log_votes", ascending=False)
    id_to_label = dict(zip(catalog["movieId"].astype(int), catalog["display_label"]))
    all_movie_ids = catalog["movieId"].astype(int).tolist()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Untouched Test F1", f"{winner['f1'] * 100:.2f}%")
    k2.metric("ROC-AUC", f"{winner['roc_auc']:.4f}")
    k3.metric("Precision@10", f"{winner['precision_at_10'] * 100:.2f}%")
    k4.metric("NDCG@10", f"{winner['ndcg_at_10'] * 100:.2f}%")
    k5.metric("Catalog Movies", f"{metrics['catalog_size']:,}")

    st.markdown("#### 1. Pick 10 Movies You Like (or load a sample taste profile)")
    if "ai_reco_selected_ids" not in st.session_state:
        st.session_state["ai_reco_selected_ids"] = _resolve_preset_ids(
            catalog, PRESET_QUERIES["Sci-Fi Mind-Benders"]
        )

    btn_cols = st.columns(5)
    for idx, (preset_name, queries) in enumerate(PRESET_QUERIES.items()):
        if btn_cols[idx].button(preset_name, key=f"preset_{idx}", use_container_width=True):
            st.session_state["ai_reco_selected_ids"] = _resolve_preset_ids(catalog, queries)
    if btn_cols[4].button("Clear Selection", key="preset_clear", use_container_width=True):
        st.session_state["ai_reco_selected_ids"] = []

    selected_ids = st.multiselect(
        "Search and select exactly 10 movies",
        options=all_movie_ids,
        format_func=lambda mid: id_to_label.get(int(mid), str(mid)),
        max_selections=10,
        key="ai_reco_selected_ids",
    )

    top_n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10, key="ai_reco_top_n")

    count = len(selected_ids)
    if count == 10:
        st.success(f"Selected: {count} / 10 movies — ready to recommend.")
    else:
        st.info(f"Selected: {count} / 10 movies. Pick {10 - count} more movie(s) to generate recommendations.")

    run_clicked = st.button("Get AI Recommendations", type="primary", key="ai_reco_submit")
    if run_clicked or (count == 10 and "ai_reco_last_recs" not in st.session_state):
        if count != 10:
            st.warning(f"Please select exactly 10 movies (currently {count}).")
        else:
            with st.spinner("Scoring 16,000+ candidate movies..."):
                try:
                    recs = recommend_from_10_movies(
                        [int(m) for m in selected_ids],
                        artifacts=artifacts,
                        top_n=top_n,
                    )
                    st.session_state["ai_reco_last_recs"] = recs
                except Exception as exc:
                    st.error(f"Recommendation failed: {exc}")

    if "ai_reco_last_recs" in st.session_state and count == 10:
        recs = st.session_state["ai_reco_last_recs"]
        st.markdown("#### 2. Top Recommended Movies For You")
        display_df = recs[
            ["display_label", "genres", "imdb_rating", "like_prob", "taste_match", "because_you_liked"]
        ].rename(
            columns={
                "display_label": "Movie",
                "genres": "Genres",
                "imdb_rating": "IMDb Rating",
                "like_prob": "AI Like Prob",
                "taste_match": "Taste Match",
                "because_you_liked": "Because You Liked",
            }
        ).copy()
        display_df["AI Like Prob"] = (display_df["AI Like Prob"] * 100).round(1).astype(str) + "%"
        display_df["Taste Match"] = (display_df["Taste Match"] * 100).round(1).astype(str) + "%"
        display_df["IMDb Rating"] = display_df["IMDb Rating"].round(1)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        fig = px.bar(
            recs.iloc[::-1],
            x="like_prob",
            y="display_label",
            orientation="h",
            text_auto=".1%",
            color_discrete_sequence=[PALETTE["primary"]],
            labels={"like_prob": "Predicted Like Probability", "display_label": "Recommended Movie"},
            hover_data=["genres", "because_you_liked"],
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(
            height=max(340, 34 * len(recs)),
            margin=dict(l=10, r=40, t=20, b=10),
            dragmode=False,
        )
        fig.update_xaxes(tickformat=".0%", range=[0, 1.08], dtick=0.2, fixedrange=True)
        fig.update_yaxes(fixedrange=True)
        st.plotly_chart(
            fig,
            width="stretch",
            config={"scrollZoom": False, "displayModeBar": False, "doubleClick": False},
        )

    with st.expander("Model Evaluation & Benchmark Comparison (Untouched Test Users)"):
        st.caption(
            f"Evaluated on {metrics['split_counts']['test_users']:,} held-out Test users "
            f"({metrics['split_counts']['test_examples']:,} interactions) unseen during training and tuning."
        )
        bench_rows = []
        for model_name, vals in metrics["benchmarks"].items():
            bench_rows.append(
                {
                    "Model": model_name,
                    "Val F1": vals.get("val_f1"),
                    "Test F1": vals.get("f1"),
                    "Precision": vals.get("precision"),
                    "Recall": vals.get("recall"),
                    "ROC-AUC": vals.get("roc_auc"),
                    "PR-AUC": vals.get("pr_auc"),
                    "Precision@10": vals.get("precision_at_10"),
                    "NDCG@10": vals.get("ndcg_at_10"),
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)
