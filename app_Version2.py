from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ------------------------------------------------------------
# Page setup and visual style
# ------------------------------------------------------------
st.set_page_config(
    page_title="Movie NLP Insights",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 5% 0%, rgba(80, 90, 220, 0.13), transparent 28%),
            radial-gradient(circle at 95% 10%, rgba(22, 185, 160, 0.10), transparent 25%),
            #f7f8fc;
    }
    [data-testid="stHeader"] { background: rgba(247, 248, 252, 0.85); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #121a35 0%, #202c50 100%);
    }
    [data-testid="stSidebar"] * { color: #f5f7ff; }
    .hero {
        padding: 1.5rem 1.8rem;
        border-radius: 22px;
        color: white;
        background: linear-gradient(115deg, #182449 0%, #3746a5 55%, #168e91 100%);
        box-shadow: 0 12px 30px rgba(27, 38, 91, 0.18);
        margin: 0.4rem 0 1.3rem 0;
    }
    .hero h1 { margin: 0; font-size: 2.25rem; }
    .hero p { margin: 0.45rem 0 0 0; opacity: 0.88; font-size: 1rem; }
    .section-label {
        color: #59627a;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .75rem;
        font-weight: 700;
        margin: .25rem 0 .4rem 0;
    }
    div[data-testid="stMetric"] {
        background: white;
        padding: 1rem 1.1rem;
        border: 1px solid #e8eaf2;
        border-radius: 16px;
        box-shadow: 0 5px 16px rgba(24, 36, 73, .05);
    }
    div[data-testid="stMetricLabel"] { color: #66708a; }
    div[data-testid="stMetricValue"] { color: #172449; }
    div[data-testid="stDataFrame"] {
        border: 1px solid #e8eaf2;
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
SENTIMENT_COLORS = {
    "Negative": "#e66b72",
    "Neutral": "#8793a8",
    "Positive": "#27a98a",
}

EXPECTED_SUPPORT_FILES = [
    "Adjusted_Rand_Index.csv",
    "All_Discovered_Clusters.csv",
    "Transformer_Cluster_Performance.csv",
    "Cohen_Kappa_Matrix.csv",
    "Overall_Model_Comparison.csv",
    "Sentiment_Distribution.csv",
]


def read_uploaded_csv(uploaded_file):
    """Read CSV while handling common exported index columns."""
    try:
        frame = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read {uploaded_file.name}: {exc}")
        return None

    frame.columns = [str(column).strip() for column in frame.columns]

    # Many pandas exports include an unnamed index column.
    unnamed = [column for column in frame.columns if column.lower().startswith("unnamed")]
    for column in unnamed:
        if frame[column].notna().any() and column == frame.columns[0]:
            frame = frame.set_index(column)
            break
        frame = frame.drop(columns=column)

    return frame


def normalize_column_name(value):
    return "".join(char.lower() for char in str(value) if char.isalnum())


def find_column(frame, candidates):
    """Return a frame column matching one of the candidate names."""
    normalized = {normalize_column_name(column): column for column in frame.columns}
    for candidate in candidates:
        match = normalized.get(normalize_column_name(candidate))
        if match is not None:
            return match
    return None


def prepare_master(frame):
    """Standardize common master-file column names where possible."""
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]

    aliases = {
        "Movie": ["Movie", "Title", "Document", "Movie Title", "Name"],
        "Sentiment Score": [
            "Sentiment Score",
            "Net Sentiment Score",
            "Net Score",
            "Polarity Score",
        ],
        "Dominant Sentiment": [
            "Dominant Sentiment",
            "Sentiment",
            "Predicted Sentiment",
        ],
        "Negative (%)": ["Negative (%)", "Negative", "Negative Probability"],
        "Neutral (%)": ["Neutral (%)", "Neutral", "Neutral Probability"],
        "Positive (%)": ["Positive (%)", "Positive", "Positive Probability"],
        "Topic": ["Topic", "Cluster", "Topic ID"],
        "Topic Label": ["Topic Label", "Cluster Label", "Topic Name"],
    }

    rename = {}
    for standard_name, candidates in aliases.items():
        existing = find_column(frame, candidates)
        if existing and existing != standard_name:
            rename[existing] = standard_name

    frame = frame.rename(columns=rename)

    if "Movie" not in frame.columns:
        frame["Movie"] = [f"Row {i + 1}" for i in range(len(frame))]

    frame["Movie"] = frame["Movie"].astype(str)
    frame["Movie"] = frame["Movie"].str.replace(r"^\d+_", "", regex=True)

    for column in [
        "Sentiment Score",
        "Negative (%)",
        "Neutral (%)",
        "Positive (%)",
        "Topic",
    ]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "Dominant Sentiment" in frame.columns:
        frame["Dominant Sentiment"] = (
            frame["Dominant Sentiment"].astype(str).str.strip().str.title()
        )

    if "Topic Label" in frame.columns:
        frame["Topic Label"] = frame["Topic Label"].fillna("Unlabelled topic").astype(str)

    return frame


def numeric_columns(frame):
    return [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]


def show_download(frame, filename, label="Download CSV"):
    st.download_button(
        label=label,
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        use_container_width=False,
    )


def show_matrix(frame, title, colorscale="Blues", value_format=".2f"):
    """Display a labeled numeric matrix as a Plotly heatmap and table."""
    if frame is None or frame.empty:
        st.info(f"No data available for {title.lower()}.")
        return

    matrix = frame.copy()
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)

    for column in matrix.columns:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce")

    matrix = matrix.select_dtypes(include="number")
    if matrix.empty:
        st.info(f"No numeric values available for {title.lower()}.")
        return

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.to_numpy(),
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            colorscale=colorscale,
            text=matrix.to_numpy(),
            texttemplate=f"%{{text:{value_format}}}",
            hovertemplate="Row: %{y}<br>Column: %{x}<br>Value: %{z:.3f}<extra></extra>",
            colorbar={"title": "Score"},
        )
    )
    fig.update_layout(
        title=title,
        height=max(430, 55 * len(matrix)),
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis_title="",
        yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(matrix.round(4), use_container_width=True)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🎬 Movie NLP Insights</h1>
      <p>Explore movie sentiment, topic clusters, and transformer model comparisons.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Uploads
# ------------------------------------------------------------
st.sidebar.markdown("## 📂 Dashboard data")
master_file = st.sidebar.file_uploader(
    "Upload the master analysis CSV",
    type=["csv"],
    help="For example: Master_Movie_NLP_Analysis.csv",
    key="master_upload",
)

support_files = st.sidebar.file_uploader(
    "Upload supporting analysis CSVs (optional)",
    type=["csv"],
    accept_multiple_files=True,
    help="You can upload the six CSV files generated by the analysis.",
    key="support_upload",
)

st.sidebar.caption("Expected optional files:")
for filename in EXPECTED_SUPPORT_FILES:
    st.sidebar.caption(f"• {filename}")

if master_file is None:
    st.info(
        "Upload your master CSV in the sidebar to begin. "
        "Supporting CSVs can be uploaded there as well."
    )
    st.stop()

master_raw = read_uploaded_csv(master_file)
if master_raw is None:
    st.stop()

master = prepare_master(master_raw)

support_data = {}
for uploaded in support_files:
    frame = read_uploaded_csv(uploaded)
    if frame is not None:
        support_data[Path(uploaded.name).name.lower()] = frame

def support_by_name(filename):
    return support_data.get(filename.lower())


# ------------------------------------------------------------
# Navigation and filters
# ------------------------------------------------------------
pages = [
    "✨ Overview",
    "💬 Sentiment explorer",
    "🧩 Topics & clusters",
    "🤖 Model comparison",
    "📋 Data tables",
]
page = st.sidebar.radio("Navigate", pages)

st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")

filtered = master.copy()

if "Dominant Sentiment" in filtered.columns:
    available_sentiments = sorted(
        filtered["Dominant Sentiment"].dropna().astype(str).unique().tolist()
    )
    selected_sentiments = st.sidebar.multiselect(
        "Dominant sentiment",
        available_sentiments,
        default=available_sentiments,
    )
    filtered = filtered[filtered["Dominant Sentiment"].isin(selected_sentiments)]

if "Sentiment Score" in filtered.columns and filtered["Sentiment Score"].notna().any():
    min_score = float(filtered["Sentiment Score"].min())
    max_score = float(filtered["Sentiment Score"].max())
    if min_score < max_score:
        score_limits = st.sidebar.slider(
            "Sentiment score range",
            min_value=min_score,
            max_value=max_score,
            value=(min_score, max_score),
        )
        filtered = filtered[
            filtered["Sentiment Score"].between(score_limits[0], score_limits[1])
        ]

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# ------------------------------------------------------------
# Shared chart helpers
# ------------------------------------------------------------
def sentiment_counts(frame):
    if "Dominant Sentiment" not in frame.columns:
        return None
    return (
        frame["Dominant Sentiment"]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Movies")
    )


def sentiment_probability_columns(frame):
    return [
        column
        for column in ["Negative (%)", "Neutral (%)", "Positive (%)"]
        if column in frame.columns
    ]


# ------------------------------------------------------------
# Overview
# ------------------------------------------------------------
if page == "✨ Overview":
    st.markdown('<div class="section-label">At a glance</div>', unsafe_allow_html=True)
    st.header("Your movie analysis, at a glance")

    row_count = len(filtered)
    score_mean = (
        filtered["Sentiment Score"].mean()
        if "Sentiment Score" in filtered.columns
        else None
    )
    topic_count = (
        filtered["Topic"].nunique()
        if "Topic" in filtered.columns
        else None
    )

    counts = sentiment_counts(filtered)
    sentiment_n = counts.set_index("Sentiment")["Movies"].to_dict() if counts is not None else {}

    metrics = st.columns(5)
    metrics[0].metric("Movies", f"{row_count:,}")
    metrics[1].metric("Positive", f"{int(sentiment_n.get('Positive', 0)):,}")
    metrics[2].metric("Neutral", f"{int(sentiment_n.get('Neutral', 0)):,}")
    metrics[3].metric("Negative", f"{int(sentiment_n.get('Negative', 0)):,}")
    metrics[4].metric(
        "Avg. sentiment score",
        f"{score_mean:.3f}" if score_mean is not None and pd.notna(score_mean) else "N/A",
    )

    if topic_count is not None:
        st.caption(f"Topics/clusters represented in filtered data: {topic_count}")

    left, right = st.columns(2)

    with left:
        st.subheader("Dominant sentiment mix")
        if counts is not None and not counts.empty:
            fig = px.pie(
                counts,
                names="Sentiment",
                values="Movies",
                hole=0.56,
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("The master file has no dominant sentiment column.")

    with right:
        st.subheader("Sentiment probability averages")
        probability_cols = sentiment_probability_columns(filtered)
        if probability_cols:
            averages = filtered[probability_cols].mean().rename_axis("Sentiment").reset_index(name="Average (%)")
            averages["Sentiment"] = averages["Sentiment"].str.replace(" (%)", "", regex=False).str.title()
            fig = px.bar(
                averages,
                x="Sentiment",
                y="Average (%)",
                color="Sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                text_auto=".1f",
            )
            fig.update_layout(
                showlegend=False,
                yaxis_title="Average model probability (%)",
                xaxis_title="",
                height=380,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sentiment probability columns were not found in the master file.")

    left, right = st.columns(2)

    with left:
        st.subheader("Sentiment score distribution")
        if "Sentiment Score" in filtered.columns:
            fig = px.histogram(
                filtered.dropna(subset=["Sentiment Score"]),
                x="Sentiment Score",
                nbins=35,
                color_discrete_sequence=["#5667d8"],
                marginal="box",
            )
            fig.add_vline(x=0, line_dash="dash", line_color="#e66b72")
            fig.update_layout(
                xaxis_title="Positive probability − negative probability",
                yaxis_title="Number of movies",
                height=370,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sentiment Score was not found in the master file.")

    with right:
        st.subheader("Most positive and negative scores")
        if "Sentiment Score" in filtered.columns:
            extremes = pd.concat(
                [
                    filtered.nsmallest(8, "Sentiment Score"),
                    filtered.nlargest(8, "Sentiment Score"),
                ]
            ).drop_duplicates(subset=["Movie"]).sort_values("Sentiment Score")
            fig = px.bar(
                extremes,
                x="Sentiment Score",
                y="Movie",
                color="Sentiment Score",
                color_continuous_scale=["#e66b72", "#f0f1f5", "#27a98a"],
                hover_data=[
                    column
                    for column in ["Dominant Sentiment", "Negative (%)", "Neutral (%)", "Positive (%)"]
                    if column in extremes.columns
                ],
            )
            fig.update_layout(
                yaxis_title="",
                xaxis_title="Sentiment score",
                height=520,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sentiment Score was not found in the master file.")

    st.subheader("Preview")
    st.dataframe(filtered.head(15), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# Sentiment explorer
# ------------------------------------------------------------
elif page == "💬 Sentiment explorer":
    st.header("💬 Sentiment explorer")
    st.caption("Filter, compare, and inspect sentiment results for individual movies.")

    if "Sentiment Score" not in filtered.columns:
        st.warning("The uploaded master CSV does not include a Sentiment Score column.")
    else:
        query = st.text_input("Search movie title")
        sentiment_view = filtered.copy()
        if query:
            sentiment_view = sentiment_view[
                sentiment_view["Movie"].str.contains(query, case=False, na=False)
            ]

        if sentiment_view.empty:
            st.warning("No movies match your search.")
        else:
            a, b = st.columns(2)

            with a:
                st.subheader("Score vs. probability")
                if {"Positive (%)", "Negative (%)"}.issubset(sentiment_view.columns):
                    fig = px.scatter(
                        sentiment_view,
                        x="Negative (%)",
                        y="Positive (%)",
                        color="Dominant Sentiment" if "Dominant Sentiment" in sentiment_view.columns else None,
                        color_discrete_map=SENTIMENT_COLORS,
                        hover_name="Movie",
                        hover_data=["Sentiment Score"],
                        size_max=16,
                    )
                    fig.update_layout(height=430)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Positive (%) and Negative (%) columns are needed for this chart.")

            with b:
                st.subheader("Score by dominant sentiment")
                if "Dominant Sentiment" in sentiment_view.columns:
                    fig = px.box(
                        sentiment_view,
                        x="Dominant Sentiment",
                        y="Sentiment Score",
                        color="Dominant Sentiment",
                        color_discrete_map=SENTIMENT_COLORS,
                        points="outliers",
                    )
                    fig.add_hline(y=0, line_dash="dash", line_color="#556078")
                    fig.update_layout(showlegend=False, height=430)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Dominant Sentiment was not found in the master file.")

            st.subheader("Ranked movies")
            sort_choice = st.selectbox(
                "Sort results",
                ["Most positive first", "Most negative first"],
            )
            ascending = sort_choice == "Most negative first"
            ranked = sentiment_view.sort_values("Sentiment Score", ascending=ascending)

            preferred = [
                "Movie",
                "Dominant Sentiment",
                "Sentiment Score",
                "Negative (%)",
                "Neutral (%)",
                "Positive (%)",
            ]
            columns = [column for column in preferred if column in ranked.columns]
            columns += [
                column
                for column in ranked.columns
                if column not in columns and column not in ["Movie"]
            ]
            st.dataframe(
                ranked[columns].round(4),
                use_container_width=True,
                hide_index=True,
                height=520,
            )
            show_download(ranked[columns], "filtered_sentiment_results.csv")


# ------------------------------------------------------------
# Topics and clusters
# ------------------------------------------------------------
elif page == "🧩 Topics & clusters":
    st.header("🧩 Topics & clusters")
    st.caption("Explore discovered clusters and compare their labels, size, and keywords.")

    topics = support_by_name("All_Discovered_Clusters.csv")

    if topics is None:
        st.info(
            "Upload `All_Discovered_Clusters.csv` in the supporting files uploader "
            "to enable the topic explorer."
        )
    else:
        topics = topics.copy()
        topics.columns = [str(column).strip() for column in topics.columns]

        if "Transformer" in topics.columns:
            transformer_options = sorted(topics["Transformer"].dropna().astype(str).unique())
            selected_transformer = st.selectbox(
                "Embedding model",
                ["All models"] + transformer_options,
            )
            if selected_transformer != "All models":
                topics = topics[topics["Transformer"].astype(str) == selected_transformer]

        if "Topic Label" in topics.columns:
            label_query = st.text_input("Search topic label or keyword")
            if label_query:
                search_columns = [
                    column
                    for column in ["Topic Label", "Representative Keywords"]
                    if column in topics.columns
                ]
                mask = pd.Series(False, index=topics.index)
                for column in search_columns:
                    mask |= topics[column].astype(str).str.contains(
                        label_query, case=False, na=False
                    )
                topics = topics[mask]

        if "Absolute Frequency" in topics.columns and "Topic Label" in topics.columns:
            st.subheader("Largest clusters")
            chart_df = topics.nlargest(20, "Absolute Frequency").sort_values("Absolute Frequency")
            fig = px.bar(
                chart_df,
                x="Absolute Frequency",
                y="Topic Label",
                color="Transformer" if "Transformer" in chart_df.columns else "Absolute Frequency",
                orientation="h",
                hover_data=[
                    column
                    for column in ["Relative Frequency (%)", "Row Coverage", "Representative Keywords"]
                    if column in chart_df.columns
                ],
            )
            fig.update_layout(height=max(450, 28 * len(chart_df)), yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Discovered topic table")
        st.dataframe(topics, use_container_width=True, hide_index=True, height=600)
        show_download(topics, "filtered_discovered_topics.csv")

    # Show available master topic data too.
    if "Topic" in master.columns:
        st.subheader("Topic assignments in the master file")
        topic_master = filtered.copy()
        if "Topic Label" in topic_master.columns:
            topic_master = topic_master.sort_values(["Topic", "Movie"], na_position="last")
        st.dataframe(topic_master, use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# Model comparison
# ------------------------------------------------------------
elif page == "🤖 Model comparison":
    st.header("🤖 Transformer model comparison")
    st.caption("Compare sentiment classifiers and embedding models using the supplied evaluation results.")

    model_comparison = support_by_name("Overall_Model_Comparison.csv")
    sentiment_distribution = support_by_name("Sentiment_Distribution.csv")
    kappa = support_by_name("Cohen_Kappa_Matrix.csv")
    ari = support_by_name("Adjusted_Rand_Index.csv")
    performance = support_by_name("Transformer_Cluster_Performance.csv")

    if model_comparison is not None:
        model_comparison = model_comparison.copy()
        if "Model" not in model_comparison.columns and not isinstance(model_comparison.index, pd.RangeIndex):
            model_comparison = model_comparison.reset_index().rename(columns={"index": "Model"})

        st.subheader("Average sentiment scores by classifier")
        plot_cols = [
            column
            for column in ["Positive (%)", "Negative (%)", "Neutral (%)"]
            if column in model_comparison.columns
        ]
        if "Model" in model_comparison.columns and plot_cols:
            long_df = model_comparison.melt(
                id_vars="Model",
                value_vars=plot_cols,
                var_name="Sentiment",
                value_name="Average (%)",
            ).dropna(subset=["Average (%)"])
            long_df["Sentiment"] = long_df["Sentiment"].str.replace(" (%)", "", regex=False).str.title()
            fig = px.bar(
                long_df,
                x="Model",
                y="Average (%)",
                color="Sentiment",
                barmode="group",
                color_discrete_map=SENTIMENT_COLORS,
                text_auto=".1f",
            )
            fig.update_layout(height=430, xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Classifier summary table")
        st.dataframe(model_comparison, use_container_width=True, hide_index=True)
        show_download(model_comparison, "overall_model_comparison.csv")
    else:
        st.info("Upload `Overall_Model_Comparison.csv` to view classifier averages.")

    if sentiment_distribution is not None:
        st.subheader("Dominant sentiment distribution by classifier")
        if "Model" not in sentiment_distribution.columns and not isinstance(
            sentiment_distribution.index, pd.RangeIndex
        ):
            sentiment_distribution = sentiment_distribution.reset_index().rename(
                columns={"index": "Model"}
            )
        dist_cols = [
            column
            for column in ["Negative", "Neutral", "Positive"]
            if column in sentiment_distribution.columns
        ]
        if "Model" in sentiment_distribution.columns and dist_cols:
            long_dist = sentiment_distribution.melt(
                id_vars="Model",
                value_vars=dist_cols,
                var_name="Sentiment",
                value_name="Share (%)",
            )
            fig = px.bar(
                long_dist,
                x="Model",
                y="Share (%)",
                color="Sentiment",
                barmode="stack",
                color_discrete_map=SENTIMENT_COLORS,
                text_auto=".1f",
            )
            fig.update_layout(height=430, xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sentiment_distribution, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        if kappa is not None:
            show_matrix(kappa, "Cohen’s Kappa: sentiment classifier agreement", "RdYlGn", ".2f")
        else:
            st.info("Upload `Cohen_Kappa_Matrix.csv` to view classifier agreement.")

    with right:
        if ari is not None:
            show_matrix(ari, "Adjusted Rand Index: clustering agreement", "YlGnBu", ".2f")
        else:
            st.info("Upload `Adjusted_Rand_Index.csv` to view clustering agreement.")

    if performance is not None:
        st.subheader("Embedding model performance")
        performance = performance.copy()
        if "Transformer" not in performance.columns and not isinstance(
            performance.index, pd.RangeIndex
        ):
            performance = performance.reset_index().rename(columns={"index": "Transformer"})

        if "Transformer" in performance.columns:
            metric_options = [
                column
                for column in [
                    "Number of Clusters",
                    "C_v Coherence",
                    "NPMI Coherence",
                    "Topic Diversity",
                    "Silhouette Score",
                    "Outliers (%)",
                    "Classified Passages (%)",
                    "Row Coverage (%)",
                    "Total Execution Time (s)",
                ]
                if column in performance.columns
            ]

            if metric_options:
                chosen_metrics = st.multiselect(
                    "Performance metrics to compare",
                    metric_options,
                    default=metric_options[: min(4, len(metric_options))],
                )
                if chosen_metrics:
                    long_perf = performance.melt(
                        id_vars="Transformer",
                        value_vars=chosen_metrics,
                        var_name="Metric",
                        value_name="Value",
                    )
                    fig = px.bar(
                        long_perf,
                        x="Transformer",
                        y="Value",
                        color="Metric",
                        barmode="group",
                        facet_col="Metric",
                        facet_col_wrap=2,
                    )
                    fig.update_layout(height=650, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

        st.dataframe(performance, use_container_width=True, hide_index=True)
        show_download(performance, "transformer_cluster_performance.csv")
    else:
        st.info(
            "Upload `Transformer_Cluster_Performance.csv` to view embedding-model metrics."
        )


# ------------------------------------------------------------
# Data tables
# ------------------------------------------------------------
elif page == "📋 Data tables":
    st.header("📋 Data tables")
    st.caption("Inspect and download the uploaded master file and supporting datasets.")

    st.subheader(f"Master dataset · {len(filtered):,} filtered rows")
    all_cols = filtered.columns.tolist()
    chosen_cols = st.multiselect(
        "Choose columns to display",
        all_cols,
        default=all_cols[: min(12, len(all_cols))],
    )

    if chosen_cols:
        st.dataframe(
            filtered[chosen_cols],
            use_container_width=True,
            hide_index=True,
            height=540,
        )
        show_download(filtered[chosen_cols], "master_analysis_filtered.csv")
    else:
        st.info("Select one or more columns to display.")

    st.markdown("---")
    st.subheader("Supporting datasets")

    support_order = [
        "Adjusted_Rand_Index.csv",
        "All_Discovered_Clusters.csv",
        "Transformer_Cluster_Performance.csv",
        "Cohen_Kappa_Matrix.csv",
        "Overall_Model_Comparison.csv",
        "Sentiment_Distribution.csv",
    ]

    available_support = [
        filename
        for filename in support_order
        if support_by_name(filename) is not None
    ]

    if not available_support:
        st.info("No supporting CSVs have been uploaded.")
    else:
        for filename in available_support:
            with st.expander(filename, expanded=False):
                frame = support_by_name(filename)
                st.dataframe(frame, use_container_width=True, height=420)
                show_download(
                    frame.reset_index() if not isinstance(frame.index, pd.RangeIndex) else frame,
                    filename.replace(".csv", "_download.csv"),
                    label=f"Download {filename}",
                )

st.sidebar.markdown("---")
st.sidebar.caption("Movie NLP Insights · Streamlit dashboard")