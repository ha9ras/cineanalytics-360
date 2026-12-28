"""Movie overview KPIs and descriptive visualizations."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import PALETTE


def _runtime_distribution(runtime: pd.Series) -> pd.DataFrame:
    """Build visible fixed-width runtime bins plus an explicit long-runtime bucket.

    Args:
        runtime: Runtime values in minutes.

    Returns:
        Non-empty histogram bins, including a final bucket for values over 300 minutes.
    """
    values = pd.to_numeric(runtime, errors="coerce")
    values = values[values.notna() & np.isfinite(values) & (values > 0)]
    if values.empty:
        return pd.DataFrame(columns=["runtime_range", "movie_count"])

    # Fixed-width labels avoid duplicate rounded labels from logarithmic bins. The
    # overflow bin keeps extreme runtimes visible without flattening normal films.
    edges = np.arange(0, 301, 10, dtype=float)
    counts, _ = np.histogram(values[values <= 300], bins=edges)
    ranges = [f"{int(left)}–{int(right)}" for left, right in zip(edges[:-1], edges[1:])]
    over_300 = int((values > 300).sum())
    ranges.append(">300")
    counts = np.append(counts, over_300)
    result = pd.DataFrame({"runtime_range": ranges, "movie_count": counts})
    return result.loc[result["movie_count"] > 0].reset_index(drop=True)


def _apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Filter movie rows by the global release-year and genre selections.

    Args:
        df: Gold movie analysis data.
        filters: Dictionary containing year_min, year_max, and genres.

    Returns:
        A filtered Pandas DataFrame.

    Raises:
        KeyError: If a required filter key or data column is missing.
    """
    mask = df["startYear"].between(filters["year_min"], filters["year_max"])
    if filters["genres"]:
        mask &= df["primary_genre"].isin(filters["genres"])
    return df.loc[mask].copy()


def render_tab(df: pd.DataFrame, filters: dict) -> None:
    """Show dataset KPIs, release trends, genre patterns, and rating distributions.

    Args:
        df: Gold movie analysis data.
        filters: Global release-year and genre filters from Streamlit session state.

    Returns:
        None. Renders metrics, Plotly charts, and summary tables.

    Raises:
        Exception: Displays a clear dashboard error for charting failures.
    """
    try:
        movies = _apply_filters(df, filters)
        st.subheader("Movie dataset overview")
        st.caption(
            "IMDb ratings and vote counts describe audience activity on IMDb. "
            "They are not box-office or financial performance measures."
        )
        if movies.empty:
            st.warning("No movies match the selected filters.")
            return

        runtime = movies["runtimeMinutes"].dropna()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Movies analyzed", f"{len(movies):,}")
        c2.metric("Mean IMDb rating", f"{movies['averageRating'].mean():.2f} / 10")
        c3.metric("Median runtime", f"{runtime.median():.0f} min" if not runtime.empty else "N/A")
        c4.metric("IMDb votes represented", f"{movies['numVotes'].sum():,.0f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Movie releases by decade")
            decade_counts = movies.groupby("release_decade", dropna=True).size().reset_index(name="titles")
            fig = px.bar(
                decade_counts,
                x="release_decade",
                y="titles",
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"release_decade": "Release decade", "titles": "Movies"},
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Genres by volume and average rating")
            genre_stats = (
                movies.groupby("primary_genre")
                .agg(titles=("tconst", "count"), mean_rating=("averageRating", "mean"))
                .reset_index()
                .query("titles >= 25")
                .nlargest(15, "titles")
            )
            fig = px.scatter(
                genre_stats,
                x="titles",
                y="mean_rating",
                size="titles",
                color="primary_genre",
                hover_name="primary_genre",
                labels={"titles": "Movies", "mean_rating": "Mean IMDb rating"},
            )
            fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Rating distribution")
            fig = px.histogram(
                movies,
                x="averageRating",
                nbins=30,
                color_discrete_sequence=[PALETTE["secondary"]],
                labels={"averageRating": "IMDb rating"},
            )
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("Runtime distribution")
            st.caption("10-minute bins show typical runtimes; the final >300-minute bin includes very long runtimes and outliers.")
            runtime_movies = movies.loc[movies["runtimeMinutes"].notna() & (movies["runtimeMinutes"] > 0)]
            if runtime_movies.empty:
                st.info("No positive runtime values are available for this filter selection. Clear or widen the year and genre filters to include movies with runtimes.")
            else:
                runtime_bins = _runtime_distribution(runtime_movies["runtimeMinutes"])
                fig = go.Figure(go.Bar(
                    x=runtime_bins["runtime_range"],
                    y=runtime_bins["movie_count"],
                    marker_color=PALETTE["tertiary"],
                    hovertemplate="Runtime: %{x} minutes<br>Movies: %{y:,}<extra></extra>",
                ))
                fig.update_layout(xaxis_title="Runtime range (minutes)", yaxis_title="Movies")
                fig.update_xaxes(tickangle=-45)
                fig.update_layout(height=330, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Highest-rated titles with at least 1,000 votes")
        rated_titles = movies.loc[movies["numVotes"] >= 1000].nlargest(15, "averageRating")
        st.dataframe(
            rated_titles[["primaryTitle", "startYear", "primary_genre", "averageRating", "numVotes"]],
            use_container_width=True,
            hide_index=True,
        )
    except Exception as exc:
        st.error(f"Could not render the movie overview: {exc}")
