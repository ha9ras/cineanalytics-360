"""Streamlit entry point for interactive IMDb movie and TV analysis."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.config import GOLD_PATHS
from dashboard.tabs.ai_recommender import render_tab as render_ai_recommender
from dashboard.tabs.feature_analysis import render_tab as render_feature_analysis
from dashboard.tabs.overview import render_tab as render_overview
from dashboard.tabs.preprocessing import render_tab as render_preprocessing
from dashboard.tabs.tv_analysis import render_tab as render_tv_analysis

st.set_page_config(
    page_title="CineAnalytics 360 — IMDb Movie and TV Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading the Gold movie analysis table...")
def load_movie_data() -> pd.DataFrame:
    """Read the precomputed descriptive Gold table into a cached Pandas frame.

    Args:
        None.

    Returns:
        Gold movie analysis data for dashboard filtering and charts.

    Raises:
        FileNotFoundError: If the Gold table has not been built by the pipeline.
        Exception: Propagates Parquet or Pandas read errors.
    """
    path = GOLD_PATHS["movies"]
    if not path.exists():
        raise FileNotFoundError(
            f"Gold analysis data is missing at {path}. Run `python pipeline/run.py --all` first."
        )
    return pd.read_parquet(path)


@st.cache_data(show_spinner="Loading the Gold TV series table...")
def load_tv_data() -> pd.DataFrame:
    """Read the precomputed one-row-per-series Gold TV table.

    Args:
        None.

    Returns:
        Gold TV series data with episode-level metrics aggregated to parent titles.

    Raises:
        FileNotFoundError: If the TV table has not been built by the pipeline.
        Exception: Propagates Parquet or Pandas read errors.
    """
    path = GOLD_PATHS["tv_series"]
    if not path.exists():
        raise FileNotFoundError(
            f"Gold TV data is missing at {path}. Run `python pipeline/run.py --all` first."
        )
    return pd.read_parquet(path)


def main() -> None:
    """Render global filters and route to the analysis dashboard tabs.

    Args:
        None.

    Returns:
        None.

    Raises:
        None. Data-loading failures are shown as actionable dashboard errors.
    """
    st.title("🎬 CineAnalytics 360")
    st.caption(
        "Interactive analysis of IMDb movies and TV series, including genres, ratings, votes, "
        "runtimes, seasons, and episode summaries. The rating-popularity score is descriptive; "
        "it is not revenue or ROI."
    )
    try:
        df_movies = load_movie_data()
        df_tv = load_tv_data()
    except Exception as exc:
        st.error(f"Could not load the analysis data: {exc}")
        return

    valid_years = df_movies["startYear"].dropna()
    if valid_years.empty:
        st.error("The movie analysis table has no usable release years.")
        return
    min_year, max_year = int(valid_years.min()), int(valid_years.max())
    if "year_range" not in st.session_state:
        st.session_state["year_range"] = (min_year, max_year)
    genres = sorted(df_movies["primary_genre"].dropna().unique().tolist())
    if "selected_genres" not in st.session_state:
        st.session_state["selected_genres"] = []

    st.sidebar.header("Explore the dataset")
    year_range = st.sidebar.slider(
        "Release year range",
        min_value=min_year,
        max_value=max_year,
        key="year_range",
    )
    selected_genres = st.sidebar.multiselect(
        "Primary genres (empty means all)",
        options=genres,
        key="selected_genres",
    )
    filters = {
        "year_min": year_range[0],
        "year_max": year_range[1],
        "genres": selected_genres,
    }
    st.sidebar.info(f"**Movies in Gold table:** {len(df_movies):,}")

    preparation_tab, overview_tab, tv_tab, relationship_tab, reco_tab = st.tabs(
        ["Data Preparation", "Movie Overview", "TV Series", "Feature Relationships", "AI Movie Recommender"]
    )
    with preparation_tab:
        render_preprocessing(df_movies, filters)
    with overview_tab:
        render_overview(df_movies, filters)
    with tv_tab:
        render_tv_analysis(df_tv, filters)
    with relationship_tab:
        render_feature_analysis(df_movies, filters)
    with reco_tab:
        render_ai_recommender(df_movies, filters)


if __name__ == "__main__":
    main()
