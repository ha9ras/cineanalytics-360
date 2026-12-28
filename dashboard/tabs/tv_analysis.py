"""Series-level descriptive analysis built from aggregated IMDb episodes."""

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.config import PALETTE


def render_tab(df: pd.DataFrame, filters: dict) -> None:
    """Render TV series summaries without treating episodes as standalone shows.

    Args:
        df: Gold TV data with one row per series or mini-series.
        filters: Global release-year and primary-genre filters.

    Returns:
        None. Renders series KPIs and episode/season/rating charts.

    Raises:
        Exception: Displays an actionable error if the TV view cannot render.
    """
    try:
        st.subheader("TV series overview")
        st.caption(
            "Each row represents a TV series or mini-series. Episode count, season count, "
            "and episode rating/vote summaries are aggregated by the IMDb parent series ID."
        )
        mask = df["startYear"].between(filters["year_min"], filters["year_max"])
        if filters["genres"]:
            mask &= df["primary_genre"].isin(filters["genres"])
        series = df.loc[mask].copy()
        if series.empty:
            st.warning("No TV series match the selected year and genre filters.")
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Series analyzed", f"{len(series):,}")
        c2.metric("Mean seasons", f"{series['season_count'].mean():.2f}")
        c3.metric("Mean episodes", f"{series['episode_count'].mean():.1f}")
        rated = series["average_episode_rating"].dropna()
        c4.metric("Mean episode rating", f"{rated.mean():.2f} / 10" if not rated.empty else "N/A")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Series releases by decade")
            counts = series.dropna(subset=["startYear"]).copy()
            counts["release_decade"] = (counts["startYear"] // 10) * 10
            counts = counts.groupby("release_decade").size().reset_index(name="series")
            fig = px.bar(
                counts, x="release_decade", y="series",
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"release_decade": "Release decade", "series": "TV series"},
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Series by primary genre")
            genres = series.groupby("primary_genre").size().nlargest(15).reset_index(name="series")
            fig = px.bar(
                genres, x="series", y="primary_genre", orientation="h",
                color_discrete_sequence=[PALETTE["tertiary"]],
                labels={"primary_genre": "Primary genre", "series": "TV series"},
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Episode volume and average episode rating")
        rated_series = series.dropna(subset=["average_episode_rating"])
        if rated_series.empty:
            st.info("No episode ratings are available for the selected TV series.")
        else:
            fig = px.scatter(
                rated_series,
                x="episode_count",
                y="average_episode_rating",
                color="primary_genre",
                size="season_count",
                hover_name="primaryTitle",
                hover_data=["season_count", "rated_episode_count", "total_episode_votes"],
                opacity=0.6,
                labels={
                    "episode_count": "Episodes mapped to series",
                    "average_episode_rating": "Mean IMDb episode rating",
                    "season_count": "Seasons",
                },
            )
            fig.update_layout(height=470, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Series-level data sample")
        display_fields = [
            "primaryTitle", "startYear", "endYear", "primary_genre", "season_count",
            "episode_count", "rated_episode_count", "average_episode_rating",
        ]
        st.dataframe(series[display_fields].head(100), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Could not render TV series analysis: {exc}")
