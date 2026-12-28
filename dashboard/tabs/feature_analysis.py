"""Interactive pairwise and quality analysis for IMDb movie fields."""

import pandas as pd
import plotly.express as px
import streamlit as st


def _filtered_movies(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply global year and genre filters to the movie analysis table.

    Args:
        df: Gold movie analysis data.
        filters: Global dashboard filters.

    Returns:
        A filtered DataFrame copy.

    Raises:
        KeyError: If expected data columns or filter keys are missing.
    """
    mask = df["startYear"].between(filters["year_min"], filters["year_max"])
    if filters["genres"]:
        mask &= df["primary_genre"].isin(filters["genres"])
    return df.loc[mask].copy()


def _render_numeric_summary(movies: pd.DataFrame) -> None:
    """Display numeric min/mean/max and percentile summaries.

    Args:
        movies: Filtered movie rows.

    Returns:
        None. Renders a summary table in the Streamlit page.

    Raises:
        KeyError: If configured numeric fields are absent.
    """
    fields = movies.select_dtypes(include="number").columns.tolist()
    summary = movies[fields].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    summary = summary.rename(columns={"50%": "median"})
    st.dataframe(summary.round(3), use_container_width=True)


def render_tab(df: pd.DataFrame, filters: dict) -> None:
    """Render missingness, distributions, numeric associations, and runtime extremes.

    Args:
        df: Gold movie analysis data.
        filters: Global release-year and genre filters.

    Returns:
        None. Renders interactive Plotly charts and summary tables.

    Raises:
        Exception: Displays a clear error if an analysis chart cannot be rendered.
    """
    try:
        movies = _filtered_movies(df, filters)
        st.subheader("Feature relationships and data quality")
        st.caption(
            "Correlation describes association, not causation. The rating-popularity score is "
            "calculated from IMDb rating and vote count, so its relationships with those fields "
            "are partly built into the formula."
        )
        if movies.empty:
            st.warning("No movies match the selected filters.")
            return

        with st.expander("Numeric feature summary", expanded=True):
            _render_numeric_summary(movies)

        missing = pd.DataFrame({
            "feature": movies.columns,
            "missing_count": [int(movies[column].isna().sum()) for column in movies.columns],
            "missing_percent": [float(movies[column].isna().mean() * 100) for column in movies.columns],
        }).sort_values("missing_percent", ascending=False)
        st.subheader("Missing values by feature")
        st.dataframe(missing.round(2), use_container_width=True, hide_index=True)

        numeric_fields = movies.select_dtypes(include="number").columns.tolist()
        if not numeric_fields:
            st.info("No numeric features are available for pairwise analysis.")
            return
        correlation = movies[numeric_fields].corr(method="spearman")
        st.subheader("Pairwise numeric relationships")
        fig_corr = px.imshow(
            correlation,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            labels={"color": "Spearman ρ"},
            aspect="auto",
        )
        fig_corr.update_layout(height=520, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_corr, use_container_width=True)

        st.subheader("Explore any two numeric features")
        left, right = st.columns(2)
        x_field = left.selectbox("Horizontal axis", numeric_fields, index=0, key="analysis_x")
        default_y = "averageRating" if "averageRating" in numeric_fields else numeric_fields[-1]
        y_field = right.selectbox(
            "Vertical axis", numeric_fields,
            index=numeric_fields.index(default_y), key="analysis_y",
        )
        scatter_fields = [x_field, y_field, "primaryTitle", "primary_genre"]
        scatter_data = movies[scatter_fields].dropna(subset=[x_field, y_field])
        if len(scatter_data) > 5000:
            scatter_data = scatter_data.sample(5000, random_state=42)
        fig_scatter = px.scatter(
            scatter_data,
            x=x_field,
            y=y_field,
            color="primary_genre",
            hover_name="primaryTitle",
            opacity=0.55,
            labels={x_field: x_field, y_field: y_field},
        )
        if x_field == "numVotes":
            fig_scatter.update_xaxes(type="log")
        if y_field == "numVotes":
            fig_scatter.update_yaxes(type="log")
        fig_scatter.update_layout(height=500, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Runtime extremes")
        runtime = movies["runtimeMinutes"].dropna()
        valid_runtime = runtime[runtime > 0]
        if valid_runtime.empty:
            st.info("No positive runtime values are available under these filters.")
        else:
            runtime_stats = pd.DataFrame([{
                "valid_runtime_count": int(len(valid_runtime)),
                "minimum_minutes": float(valid_runtime.min()),
                "median_minutes": float(valid_runtime.median()),
                "p95_minutes": float(valid_runtime.quantile(0.95)),
                "p99_minutes": float(valid_runtime.quantile(0.99)),
                "maximum_minutes": float(valid_runtime.max()),
                "nonpositive_count": int((runtime <= 0).sum()),
            }])
            st.dataframe(runtime_stats.round(2), use_container_width=True, hide_index=True)
            st.caption(
                "Extremes are surfaced for inspection. The analysis pipeline does not silently "
                "remove or cap records."
            )
            extreme_columns = [
                column for column in ["primaryTitle", "startYear", "runtimeMinutes", "genres"]
                if column in movies.columns
            ]
            st.dataframe(
                movies.loc[movies["runtimeMinutes"] > 0].nlargest(10, "runtimeMinutes")[extreme_columns],
                use_container_width=True,
                hide_index=True,
            )
    except Exception as exc:
        st.error(f"Could not render feature analysis: {exc}")
