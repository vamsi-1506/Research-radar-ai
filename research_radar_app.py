from pathlib import Path
import re

import numpy as np
import pandas as pd
import networkx as nx
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler, normalize


st.set_page_config(
    page_title="ResearchRadar AI",
    page_icon="RR",
    layout="wide",
)

DATA_PATH = Path(__file__).resolve().parent / "cleaned_papers_dataset.csv"
SQL_DB_PATH = Path(__file__).resolve().parent / "research_radar.db"


@st.cache_data
def load_papers() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["publication_year"] = pd.to_numeric(df["publication_year"], errors="coerce")
    df["citation_count"] = pd.to_numeric(df["citation_count"], errors="coerce").fillna(0)
    df["reference_count"] = pd.to_numeric(df["reference_count"], errors="coerce").fillna(0)
    df["author_count"] = pd.to_numeric(df["author_count"], errors="coerce").fillna(0)
    df["references_available"] = df["references_available"].fillna(False).astype(bool)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
    df["prepared_at_utc"] = pd.to_datetime(df["prepared_at_utc"], errors="coerce", utc=True)
    df["domain"] = df["domain"].fillna("Unknown").astype(str)
    df["title"] = df["title"].fillna("Untitled").astype(str)
    df["author_ids"] = df["author_ids"].fillna("").astype(str)
    with sqlite3.connect(SQL_DB_PATH) as connection:
        df.to_sql("papers", connection, if_exists="replace", index=False)
    return df


@st.cache_data
def build_cosine_only_scores(df: pd.DataFrame) -> np.ndarray:
    work = df.reset_index(drop=True).copy()
    publication_year = pd.to_numeric(work["publication_year"], errors="coerce").fillna(0)
    valid_years = publication_year[publication_year > 0]
    anchor_year = float(valid_years.max()) if not valid_years.empty else 2020.0

    numeric = pd.DataFrame(index=work.index)
    numeric["paper_age"] = (anchor_year - publication_year).clip(lower=0)
    numeric["log_citations"] = np.log1p(
        pd.to_numeric(work["citation_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["log_references"] = np.log1p(
        pd.to_numeric(work["reference_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["log_authors"] = np.log1p(
        pd.to_numeric(work["author_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["refs_available"] = work["references_available"].fillna(False).astype(bool).astype(float)

    domain_series = work["domain"].fillna("Unknown").astype(str).str.strip()
    domain_counts = domain_series.value_counts()
    numeric["domain_log_freq"] = np.log1p(domain_series.map(domain_counts).fillna(0))

    scaled_numeric = StandardScaler().fit_transform(numeric)
    top_domains = domain_counts.head(30).index
    bucket = domain_series.where(domain_series.isin(top_domains), "Other")
    domain_matrix = pd.get_dummies(bucket, prefix="dom", dtype=float).to_numpy()

    feature_matrix = np.nan_to_num(
        np.hstack([scaled_numeric, domain_matrix]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return normalize(feature_matrix, norm="l2", axis=1)


def format_link(url: object) -> str:
    return "" if pd.isna(url) else str(url)


def citation_relationship_count(df: pd.DataFrame) -> int:
    relationship_mask = df["references_available"] & df["referenced_work_ids"].fillna("").astype(str).str.strip().ne("")
    return int(relationship_mask.sum())


@st.cache_data
def build_cluster_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    work = df.reset_index(drop=True).copy()
    publication_year = pd.to_numeric(work["publication_year"], errors="coerce").fillna(0)
    valid_years = publication_year[publication_year > 0]
    anchor_year = float(valid_years.max()) if not valid_years.empty else 2020.0

    numeric = pd.DataFrame(index=work.index)
    numeric["paper_age"] = (anchor_year - publication_year).clip(lower=0)
    numeric["log_citations"] = np.log1p(
        pd.to_numeric(work["citation_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["log_references"] = np.log1p(
        pd.to_numeric(work["reference_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["log_authors"] = np.log1p(
        pd.to_numeric(work["author_count"], errors="coerce").fillna(0).clip(lower=0)
    )
    numeric["refs_available"] = work["references_available"].fillna(False).astype(bool).astype(float)

    domain_series = work["domain"].fillna("Unknown").astype(str).str.strip()
    domain_counts = domain_series.value_counts()
    numeric["domain_log_freq"] = np.log1p(domain_series.map(domain_counts).fillna(0))

    scaled_numeric = StandardScaler().fit_transform(numeric)
    top_domains = domain_counts.head(30).index
    bucket = domain_series.where(domain_series.isin(top_domains), "Other")
    domain_matrix = pd.get_dummies(bucket, prefix="dom", dtype=float)

    feature_columns = list(numeric.columns) + list(domain_matrix.columns)
    feature_matrix = np.nan_to_num(
        np.hstack([scaled_numeric, domain_matrix.to_numpy()]),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    normalized = normalize(feature_matrix, norm="l2", axis=1)
    return normalized, feature_columns


@st.cache_resource
def build_citation_graph(df: pd.DataFrame) -> nx.DiGraph:
    work = df.reset_index(drop=True).copy()
    work["paper_id_str"] = work["paper_id"].astype(str).str.strip()
    graph = nx.DiGraph()
    paper_ids = set(work["paper_id_str"])
    graph.add_nodes_from(paper_ids)

    citing_ids = work["paper_id_str"].tolist()
    reference_columns = work["referenced_work_ids"].fillna("").astype(str).tolist()
    edges = set()
    for citing_id, raw_refs in zip(citing_ids, reference_columns):
        for ref_id in re.findall(r"[A-Za-z0-9_-]+", raw_refs):
            if ref_id.lower() not in ("nan", "none") and ref_id != citing_id:
                edges.add((citing_id, ref_id))
    all_ref_nodes = {target for _, target in edges}
    graph.add_nodes_from(all_ref_nodes)
    graph.add_edges_from(edges)
    return graph


@st.cache_data
def get_cluster_evaluation(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, object, float, float]:
    features, _ = build_cluster_features(df)
    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    labels = model.fit_predict(features)
    work = df.copy()
    work["KMeans_Cluster"] = labels
    silhouette = silhouette_score(
        features,
        labels,
        sample_size=min(5000, len(features)),
        random_state=42,
    )
    return work, labels, model, float(silhouette), float(model.inertia_)


@st.cache_data
def get_quality_metrics(df: pd.DataFrame) -> dict:
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["paper_id"].duplicated().sum())

    paper_ids = set(df["paper_id"].astype(str).str.strip())
    unresolved = 0
    total_references = 0
    for raw_refs in df["referenced_work_ids"].fillna("").astype(str):
        refs = re.findall(r"[A-Za-z0-9_-]+", raw_refs)
        for ref_id in refs:
            if ref_id.lower() not in ("nan", "none"):
                total_references += 1
                if ref_id not in paper_ids:
                    unresolved += 1

    return {
        "missing": pd.DataFrame({
            "Column": missing.index,
            "Missing count": missing.values,
            "Missing percent": missing_pct.values,
        }),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "unresolved": unresolved,
        "total_references": total_references,
    }


@st.cache_data
def get_recommendation_metrics(df: pd.DataFrame, sample_size: int = 1000) -> dict:
    features = build_cosine_only_scores(df)
    sample = np.linspace(0, len(df) - 1, min(sample_size, len(df)), dtype=int)
    recommendations = []
    for index in sample:
        scores = cosine_similarity(features[index:index + 1], features).ravel()
        scores[index] = -np.inf
        recommendations.append(set(np.argsort(-scores)[:5].tolist()))

    covered = set().union(*recommendations)
    pairwise_diversity = []
    for i in range(len(recommendations)):
        for j in range(i + 1, len(recommendations)):
            union = recommendations[i] | recommendations[j]
            if union:
                pairwise_diversity.append(
                    1 - len(recommendations[i] & recommendations[j]) / len(union)
                )
    return {
        "coverage": len(covered) / len(df),
        "diversity": float(np.mean(pairwise_diversity)) if pairwise_diversity else 0.0,
        "sample_size": len(recommendations),
        "covered_papers": len(covered),
    }


df = load_papers()

st.title("ResearchRadar AI")
st.caption("Interactive research paper discovery, recommendations, and citation exploration")

overview_tab, discovery_tab, recommendation_tab, cluster_tab, network_tab, trends_tab, quality_tab = st.tabs(
    [
        "Research Overview",
        "Research Paper Discovery",
        "Recommendations",
        "Cluster Analysis",
        "Citation Network Explorer",
        "Research Trends",
        "Data Quality and Model Evaluation",
    ]
)

with overview_tab:
    st.header("Research Overview")
    st.markdown("A summary of the collected research-paper dataset.")

    valid_years = df["publication_year"].dropna()
    year_min = int(valid_years.min()) if not valid_years.empty else 0
    year_max = int(valid_years.max()) if not valid_years.empty else 0
    median_citations = float(df["citation_count"].median())
    average_references = float(df["reference_count"].mean())
    relationship_count = citation_relationship_count(df)

    refresh_dates = df["snapshot_date"].dropna()
    refresh_text = refresh_dates.max().strftime("%Y-%m-%d") if not refresh_dates.empty else "Not available"
    prepared_dates = df["prepared_at_utc"].dropna()
    prepared_text = (
        prepared_dates.max().strftime("%Y-%m-%d %H:%M UTC")
        if not prepared_dates.empty
        else "Not available"
    )

    metric_values = [
        ("Total papers", f"{len(df):,}", "Rows in the cleaned dataset"),
        ("Research domains", f"{df['domain'].nunique():,}", "Distinct represented domains"),
        ("Publication range", f"{year_min}-{year_max}", "Earliest to latest publication year"),
        ("Median citations", f"{median_citations:,.1f}", "Median citations per paper"),
        ("Average references", f"{average_references:,.1f}", "Average reference count"),
        ("Citation relationships", f"{relationship_count:,}", "Papers with referenced-work data"),
    ]

    for start in range(0, len(metric_values), 3):
        cols = st.columns(3)
        for col, (label, value, help_text) in zip(cols, metric_values[start:start + 3]):
            col.metric(label, value, help=help_text)

    c1, c2 = st.columns(2)
    c1.metric("Data collection / snapshot date", refresh_text)
    c2.metric("Dataset refresh prepared", prepared_text)

    st.divider()
    st.subheader("Dataset composition")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        top_domains = df["domain"].value_counts().head(12).rename_axis("Domain").reset_index(name="Paper count")
        fig = px.bar(top_domains, x="Paper count", y="Domain", orientation="h", title="Top 12 research domains")
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=430)
        st.plotly_chart(fig, use_container_width=True)
    with chart_col2:
        year_counts = df["publication_year"].dropna().astype(int).value_counts().sort_index()
        year_distribution = pd.DataFrame({
            "Publication year": year_counts.index,
            "Paper count": year_counts.values,
        })
        fig = px.bar(
            year_distribution,
            x="Publication year",
            y="Paper count",
            title="Papers by publication year",
        )
        fig.update_layout(height=430)
        st.plotly_chart(fig, use_container_width=True)

with discovery_tab:
    st.header("Research Paper Discovery")
    st.info(
        "Filters are combined: matching papers must meet the selected domain, year range, "
        "minimum citation count, and author-ID criteria. Author names are not in the dataset, "
        "so the author filter uses the available author IDs."
    )

    with st.expander("Filter instructions", expanded=False):
        st.markdown(
            """
            - **Domain:** Select one or more research domains.
            - **Publication year:** Select an inclusive range.
            - **Citation count:** Set the minimum and maximum citation counts.
            - **Author:** Search author IDs using a partial match.
            - **Title/DOI:** Search paper metadata with case-insensitive text matching.
            """
        )

    filter_col1, filter_col2 = st.columns(2)
    domains = sorted(df["domain"].dropna().unique().tolist())
    selected_domains = filter_col1.multiselect("Research domain", domains)

    year_min_filter = int(valid_years.min()) if not valid_years.empty else 0
    year_max_filter = int(valid_years.max()) if not valid_years.empty else 0
    selected_years = filter_col1.slider(
        "Publication year",
        min_value=year_min_filter,
        max_value=year_max_filter,
        value=(year_min_filter, year_max_filter),
    )

    citation_min = int(df["citation_count"].min())
    citation_max = int(df["citation_count"].max())
    selected_citations = filter_col2.slider(
        "Citation count",
        min_value=citation_min,
        max_value=citation_max,
        value=(citation_min, citation_max),
    )

    author_query = filter_col2.text_input("Author ID (partial match)")
    search_query = st.text_input("Search title or DOI")

    filtered = df.copy()
    if selected_domains:
        filtered = filtered[filtered["domain"].isin(selected_domains)]
    filtered = filtered[
        filtered["publication_year"].between(selected_years[0], selected_years[1])
    ]
    filtered = filtered[
        filtered["citation_count"].between(selected_citations[0], selected_citations[1])
    ]
    if author_query.strip():
        filtered = filtered[
            filtered["author_ids"].str.contains(author_query.strip(), case=False, regex=False, na=False)
        ]
    if search_query.strip():
        search_mask = (
            filtered["title"].str.contains(search_query.strip(), case=False, regex=False, na=False)
            | filtered["DOI"].fillna("").str.contains(search_query.strip(), case=False, regex=False, na=False)
        )
        filtered = filtered[search_mask]

    st.caption(f"{len(filtered):,} papers match the selected filters.")

    table = filtered[
        ["title", "domain", "publication_year", "citation_count", "reference_count",
         "author_count", "DOI", "paper_url", "references_available"]
    ].rename(columns={
        "title": "Title",
        "domain": "Domain",
        "publication_year": "Publication year",
        "citation_count": "Citations",
        "reference_count": "References",
        "author_count": "Author count",
        "DOI": "DOI",
        "paper_url": "Source link",
        "references_available": "Citation data",
    })
    table["Source link"] = table["Source link"].map(format_link)
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Source link": st.column_config.LinkColumn("Source link", display_text="Open source"),
            "Citation data": st.column_config.CheckboxColumn("Citation data"),
        },
        height=420,
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        year_counts = filtered["publication_year"].dropna().astype(int).value_counts().sort_index()
        year_distribution = pd.DataFrame({
            "Publication year": year_counts.index,
            "Number of papers": year_counts.values,
        })
        fig = px.bar(
            year_distribution,
            x="Publication year",
            y="Number of papers",
            title="Publication-year distribution",
        )
        st.plotly_chart(fig, use_container_width=True)
    with chart_col2:
        fig = px.histogram(
            filtered,
            x="citation_count",
            nbins=40,
            labels={"citation_count": "Citation count"},
            title="Citation-count distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

with recommendation_tab:
    st.header("Paper Recommendations")
    st.markdown("Recommendations are ranked with cosine similarity over structured paper metadata.")

    title_options = df["title"].tolist()
    selected_title = st.selectbox("Choose a paper", title_options)
    top_n = st.slider("Number of recommendations", 3, 20, 5)

    if selected_title:
        selected_index = int(df.index[df["title"] == selected_title][0])
        feature_matrix = build_cosine_only_scores(df)
        scores = cosine_similarity(
            feature_matrix[selected_index:selected_index + 1],
            feature_matrix,
        ).ravel()
        scores[selected_index] = -np.inf
        indices = np.argsort(-scores)[:top_n]

        recommendations = df.iloc[indices][
            [
                "paper_id",
                "title",
                "domain",
                "publication_year",
                "citation_count",
                "reference_count",
                "paper_url",
            ]
        ].copy()
        recommendations["Cosine similarity"] = np.round(scores[indices] * 100, 2)
        recommendations = recommendations.rename(columns={
            "paper_id": "Paper ID",
            "title": "Title",
            "domain": "Domain",
            "publication_year": "Publication year",
            "citation_count": "Citations",
            "reference_count": "References",
            "paper_url": "Source link",
        })
        recommendations["Source link"] = recommendations["Source link"].map(format_link)
        st.caption("Structured metadata used: publication age, citations, references, authors, citation availability, domain frequency, and domain.")
        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Source link": st.column_config.LinkColumn("Source link", display_text="Open source"),
                "Cosine similarity": st.column_config.ProgressColumn(
                    "Cosine similarity",
                    format="%.2f%%",
                    min_value=0,
                    max_value=100,
                ),
            },
        )

with cluster_tab:
    st.header("Cluster Analysis")
    st.markdown("Papers are grouped using structured metadata and cosine-L2-normalized feature vectors.")

    cluster_features, feature_columns = build_cluster_features(df)
    cluster_count = st.slider("Number of K-Means clusters", 2, 10, 5)

    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(cluster_features)
    clustered = df.copy()
    clustered["KMeans_Cluster"] = cluster_labels

    silhouette = silhouette_score(
        cluster_features,
        cluster_labels,
        sample_size=min(5000, len(cluster_features)),
        random_state=42,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Cluster count", cluster_count)
    c2.metric("Silhouette score", f"{silhouette:.4f}")
    c3.metric("Inertia / WCSS", f"{kmeans.inertia_:,.2f}")

    cluster_sizes = clustered["KMeans_Cluster"].value_counts().sort_index()
    size_chart = pd.DataFrame({
        "Cluster": cluster_sizes.index.astype(str),
        "Paper count": cluster_sizes.values,
    })
    st.subheader("Cluster-size distribution")
    st.plotly_chart(
        px.bar(size_chart, x="Cluster", y="Paper count", text="Paper count", title="Papers per cluster"),
        use_container_width=True,
    )

    pca = PCA(n_components=2, random_state=42)
    pca_coordinates = pca.fit_transform(cluster_features)
    center_coordinates = pca.transform(kmeans.cluster_centers_)
    clustered["pca_1"] = pca_coordinates[:, 0]
    clustered["pca_2"] = pca_coordinates[:, 1]

    evr = pca.explained_variance_ratio_
    pca_sample = clustered.sample(n=min(4000, len(clustered)), random_state=42)
    pca_fig = px.scatter(
        pca_sample,
        x="pca_1",
        y="pca_2",
        color=pca_sample["KMeans_Cluster"].astype(str),
        hover_name="title",
        hover_data=["domain", "publication_year", "citation_count"],
        title="2D PCA Projection of Paper Clusters",
        labels={
            "pca_1": f"PC1 ({evr[0] * 100:.2f}% variance)",
            "pca_2": f"PC2 ({evr[1] * 100:.2f}% variance)",
        },
        opacity=0.55,
    )
    pca_fig.add_trace(go.Scatter(
        x=center_coordinates[:, 0],
        y=center_coordinates[:, 1],
        mode="markers",
        marker={"symbol": "x", "size": 16, "color": "black"},
        name="Centroids",
    ))
    st.plotly_chart(pca_fig, use_container_width=True)

    profile_rows = []
    for cluster_id in sorted(clustered["KMeans_Cluster"].unique()):
        cluster_data = clustered[clustered["KMeans_Cluster"] == cluster_id]
        top_domain = cluster_data["domain"].value_counts().index[0]
        profile_rows.append({
            "Cluster": int(cluster_id),
            "Paper count": len(cluster_data),
            "Avg citations": round(cluster_data["citation_count"].mean(), 2),
            "Median citations": round(cluster_data["citation_count"].median(), 2),
            "Avg references": round(cluster_data["reference_count"].mean(), 2),
            "Median publication year": int(cluster_data["publication_year"].median()),
            "Top domain": top_domain,
        })
    cluster_profile = pd.DataFrame(profile_rows)
    st.subheader("Cluster profile")
    st.dataframe(cluster_profile, use_container_width=True, hide_index=True)

    st.subheader("Compare clusters")
    compare_metric = st.selectbox(
        "Characteristic",
        ["citation_count", "reference_count", "publication_year"],
        format_func=lambda value: {
            "citation_count": "Citation count",
            "reference_count": "Reference count",
            "publication_year": "Publication year",
        }[value],
    )
    compare_fig = px.box(
        clustered,
        x=clustered["KMeans_Cluster"].astype(str),
        y=compare_metric,
        points=False,
        title=f"{compare_metric.replace('_', ' ').title()} by cluster",
    )
    compare_fig.update_layout(xaxis_title="Cluster")
    st.plotly_chart(compare_fig, use_container_width=True)

    st.subheader("Inspect a cluster")
    selected_cluster = st.selectbox(
        "Cluster",
        sorted(clustered["KMeans_Cluster"].unique()),
        format_func=lambda value: f"Cluster {value}",
    )
    cluster_papers = clustered[clustered["KMeans_Cluster"] == selected_cluster][
        ["title", "domain", "publication_year", "citation_count", "reference_count", "paper_url"]
    ].rename(columns={
        "title": "Title",
        "domain": "Domain",
        "publication_year": "Publication year",
        "citation_count": "Citations",
        "reference_count": "References",
        "paper_url": "Source link",
    })
    cluster_papers["Source link"] = cluster_papers["Source link"].map(format_link)
    st.dataframe(
        cluster_papers,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Source link": st.column_config.LinkColumn("Source link", display_text="Open source"),
        },
        height=420,
    )

with network_tab:
    st.header("Citation Network Explorer")
    st.markdown(
        "Explore direct references, incoming citations, node-degree statistics, and highly connected papers."
    )

    citation_graph = build_citation_graph(df)
    metadata = df.set_index(df["paper_id"].astype(str).str.strip())

    col1, col2, col3 = st.columns(3)
    col1.metric("Network nodes", f"{citation_graph.number_of_nodes():,}")
    col2.metric("Citation edges", f"{citation_graph.number_of_edges():,}")
    col3.metric("In-network paper coverage", f"{len(set(metadata.index) & set(citation_graph.nodes())):,}")

    in_degree = dict(citation_graph.in_degree())
    out_degree = dict(citation_graph.out_degree())

    st.subheader("Highly connected papers")
    hubs = sorted(in_degree.items(), key=lambda item: item[1], reverse=True)[:10]
    hub_rows = []
    for paper_id, incoming in hubs:
        if paper_id in metadata.index:
            row = metadata.loc[paper_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            hub_rows.append({
                "Paper ID": paper_id,
                "Title": row["title"],
                "Domain": row["domain"],
                "In-degree": incoming,
                "Out-degree": out_degree[paper_id],
            })
        else:
            hub_rows.append({
                "Paper ID": paper_id,
                "Title": "External / unresolved",
                "Domain": "",
                "In-degree": incoming,
                "Out-degree": out_degree[paper_id],
            })
    st.dataframe(pd.DataFrame(hub_rows), use_container_width=True, hide_index=True)

    network_title = st.selectbox(
        "Select a paper",
        df["title"].tolist(),
        key="citation_network_paper",
    )
    network_paper = df[df["title"] == network_title].iloc[0]
    paper_id = str(network_paper["paper_id"]).strip()
    node_limit = st.slider("Maximum neighborhood nodes", 5, 100, 25)

    direct_references = sorted(citation_graph.successors(paper_id))
    incoming_citations = sorted(citation_graph.predecessors(paper_id))

    def neighborhood_metadata(ids: list[str]) -> pd.DataFrame:
        rows = []
        for node_id in ids:
            if node_id in metadata.index:
                row = metadata.loc[node_id]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                rows.append({
                    "Paper ID": node_id,
                    "Title": row["title"],
                    "Publication year": row["publication_year"],
                    "Domain": row["domain"],
                    "In-degree": in_degree.get(node_id, 0),
                    "Out-degree": out_degree.get(node_id, 0),
                })
            else:
                rows.append({
                    "Paper ID": node_id,
                    "Title": "External / unresolved",
                    "Publication year": "",
                    "Domain": "",
                    "In-degree": in_degree.get(node_id, 0),
                    "Out-degree": out_degree.get(node_id, 0),
                })
        return pd.DataFrame(rows)

    degree_col1, degree_col2 = st.columns(2)
    degree_col1.metric("Selected paper in-degree", in_degree.get(paper_id, 0))
    degree_col2.metric("Selected paper out-degree", out_degree.get(paper_id, 0))

    ref_col1, ref_col2 = st.columns(2)
    with ref_col1:
        st.subheader("Direct references")
        st.dataframe(neighborhood_metadata(direct_references[:node_limit]), use_container_width=True, hide_index=True)
    with ref_col2:
        st.subheader("Papers citing this paper")
        st.dataframe(neighborhood_metadata(incoming_citations[:node_limit]), use_container_width=True, hide_index=True)

    neighborhood = {paper_id}
    neighborhood.update(direct_references[:node_limit])
    neighborhood.update(incoming_citations[:node_limit])
    subgraph = citation_graph.subgraph(neighborhood)

    if subgraph.number_of_nodes() > 1:
        positions = nx.spring_layout(subgraph, seed=42)
        edge_x = []
        edge_y = []
        for source, target in subgraph.edges():
            edge_x.extend([positions[source][0], positions[target][0], None])
            edge_y.extend([positions[source][1], positions[target][1], None])

        network_fig = go.Figure()
        network_fig.add_trace(go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 1, "color": "#9ca3af"},
            hoverinfo="none",
            name="Citation",
        ))

        node_groups = {
            "Selected paper": ([paper_id], "#ef4444", 18),
            "Direct references": ([node for node in direct_references if node in subgraph], "#2563eb", 11),
            "Incoming citations": ([node for node in incoming_citations if node in subgraph], "#16a34a", 11),
        }
        for group_name, (nodes, color, size) in node_groups.items():
            if not nodes:
                continue
            network_fig.add_trace(go.Scatter(
                x=[positions[node][0] for node in nodes if node in positions],
                y=[positions[node][1] for node in nodes if node in positions],
                mode="markers",
                marker={"size": size, "color": color},
                text=[node for node in nodes if node in positions],
                hovertemplate="<b>Paper ID %{text}</b><extra></extra>",
                name=group_name,
            ))
        network_fig.update_layout(
            height=560,
            showlegend=True,
            xaxis={"visible": False},
            yaxis={"visible": False},
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
        )
        st.subheader("Directed citation neighborhood")
        st.plotly_chart(network_fig, use_container_width=True)
    else:
        st.info("This paper has no internal direct references or incoming citations.")

with trends_tab:
    st.header("Research Trends")
    st.markdown("Trend filters update publication, domain, citation, and cluster-time comparisons.")

    trend_col1, trend_col2 = st.columns(2)
    trend_domains = sorted(df["domain"].dropna().unique())
    selected_trend_domains = trend_col1.multiselect(
        "Filter by research domain",
        trend_domains,
        key="trend_domains",
    )
    valid_years = df["publication_year"].dropna()
    trend_min = int(valid_years.min()) if not valid_years.empty else 0
    trend_max = int(valid_years.max()) if not valid_years.empty else 0
    selected_trend_years = trend_col2.slider(
        "Publication-year range",
        trend_min,
        trend_max,
        (trend_min, trend_max),
        key="trend_years",
    )

    trend_df = df[
        df["publication_year"].between(selected_trend_years[0], selected_trend_years[1])
    ].copy()
    if selected_trend_domains:
        trend_df = trend_df[trend_df["domain"].isin(selected_trend_domains)]

    if trend_df.empty:
        st.warning("No papers match the selected trend filters.")
    else:
        year_counts = trend_df["publication_year"].dropna().astype(int).value_counts().sort_index()
        year_trend = pd.DataFrame({
            "Publication year": year_counts.index,
            "Paper count": year_counts.values,
        })
        st.subheader("Publication counts by year")
        year_fig = px.bar(
            year_trend,
            x="Publication year",
            y="Paper count",
            text="Paper count",
            title="Publication counts by year",
        )
        year_fig.update_traces(
            hovertemplate="Publication year=%{x}<br>Papers=%{y}<extra></extra>"
        )
        st.plotly_chart(year_fig, use_container_width=True)
        st.caption("Interpretation: peaks identify periods with the highest publication volume in the filtered dataset.")

        domain_counts = trend_df["domain"].value_counts().head(20).sort_values(ascending=True)
        domain_trend = pd.DataFrame({
            "Research domain": domain_counts.index,
            "Paper count": domain_counts.values,
        })
        st.subheader("Publication counts by research domain")
        domain_fig = px.bar(
            domain_trend,
            x="Paper count",
            y="Research domain",
            orientation="h",
            text="Paper count",
            title="Top 20 research domains",
        )
        domain_fig.update_traces(
            hovertemplate="Domain=%{y}<br>Papers=%{x}<extra></extra>"
        )
        st.plotly_chart(domain_fig, use_container_width=True)
        st.caption("Interpretation: this chart highlights the most active domains represented in the filtered data.")

        st.subheader("Citation distributions by publication year")
        citation_fig = px.box(
            trend_df.dropna(subset=["publication_year", "citation_count"]),
            x="publication_year",
            y="citation_count",
            points=False,
            title="Citation-count distribution by publication year",
            labels={
                "publication_year": "Publication year",
                "citation_count": "Citation count",
            },
        )
        citation_fig.update_traces(
            hovertemplate="Year=%{x}<br>Citations=%{y}<extra></extra>"
        )
        st.plotly_chart(citation_fig, use_container_width=True)
        st.caption("Interpretation: the box plot shows the spread and median citation activity for each publication year.")

        st.subheader("Changes in cluster sizes over time")
        clustered_trends, _, _, _, _ = get_cluster_evaluation(trend_df)
        minimum_year = int(clustered_trends["publication_year"].dropna().min())
        maximum_year = int(clustered_trends["publication_year"].dropna().max())
        if minimum_year == maximum_year:
            st.info("Cluster-size trends require papers across at least two publication years.")
        else:
            clustered_trends["Year period"] = pd.cut(
                clustered_trends["publication_year"],
                bins=min(6, max(2, maximum_year - minimum_year + 1)),
                include_lowest=True,
            ).astype(str)
            cluster_time = (
                clustered_trends.groupby(["Year period", "KMeans_Cluster"], observed=True)
                .size()
                .rename("Paper count")
                .reset_index()
            )
            cluster_time_fig = px.line(
                cluster_time,
                x="Year period",
                y="Paper count",
                color=cluster_time["KMeans_Cluster"].astype(str),
                markers=True,
                title="Cluster-size changes across publication periods",
                labels={"KMeans_Cluster": "Cluster", "Year period": "Publication period"},
            )
            st.plotly_chart(cluster_time_fig, use_container_width=True)
            st.caption("Interpretation: cluster membership is compared across broad publication periods when enough yearly coverage exists.")

with quality_tab:
    st.header("Data Quality and Model Evaluation")
    st.markdown("Data completeness, citation integrity, clustering, recommendations, and model limitations.")

    quality = get_quality_metrics(df)
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Duplicate rows", f"{quality['duplicate_rows']:,}")
    q2.metric("Duplicate paper IDs", f"{quality['duplicate_ids']:,}")
    q3.metric("Unresolved references", f"{quality['unresolved']:,}")
    q4.metric("Total reference tokens", f"{quality['total_references']:,}")

    st.subheader("Missing-value summary")
    missing_table = quality["missing"].sort_values("Missing count", ascending=False)
    missing_table = missing_table[missing_table["Missing count"] > 0]
    if missing_table.empty:
        st.success("No missing values were detected in the dataset.")
    else:
        st.dataframe(missing_table, use_container_width=True, hide_index=True)
        missing_fig = px.bar(
            missing_table,
            x="Missing percent",
            y="Column",
            orientation="h",
            text="Missing count",
            title="Missing values by column",
        )
        missing_fig.update_traces(
            hovertemplate="Column=%{y}<br>Missing=%{text}<br>Percent=%{x}<extra></extra>"
        )
        st.plotly_chart(missing_fig, use_container_width=True)

    st.subheader("Cluster evaluation")
    _, _, cluster_model, silhouette, inertia = get_cluster_evaluation(df)
    cluster_eval1, cluster_eval2, cluster_eval3 = st.columns(3)
    cluster_eval1.metric("K-Means clusters", cluster_model.n_clusters)
    cluster_eval2.metric("Silhouette score", f"{silhouette:.4f}")
    cluster_eval3.metric("Inertia / WCSS", f"{inertia:,.2f}")
    st.caption(
        "Silhouette score evaluates separation and cohesion. A value near 1 indicates stronger separation; "
        "values near 0 indicate overlapping clusters."
    )

    st.subheader("Recommendation coverage and diversity")
    recommendation_metrics = get_recommendation_metrics(df)
    r1, r2, r3 = st.columns(3)
    r1.metric("Recommendation coverage", f"{recommendation_metrics['coverage'] * 100:.2f}%")
    r2.metric("Recommendation diversity", f"{recommendation_metrics['diversity']:.4f}")
    r3.metric("Papers represented", f"{recommendation_metrics['covered_papers']:,}")
    st.caption(
        f"Coverage and diversity are estimated from {recommendation_metrics['sample_size']:,} sampled query papers "
        "using cosine similarity and top-5 recommendations. Diversity is average Jaccard dissimilarity "
        "between recommendation sets."
    )

    st.subheader("Model settings and limitations")
    st.markdown(
        """
        **Cosine recommendation settings**
        - Structured features: publication age, log citations, log references, log author count,
          citation availability, domain frequency, and top-30 domain one-hot features.
        - Features are standardized or encoded, L2-normalized, and ranked using cosine similarity.

        **Clustering settings**
        - K-Means is fitted with 5 clusters, `random_state=42`, and `n_init=10`.
        - PCA is used only for two-dimensional visualization; cluster labels come from K-Means.

        **Limitations**
        - Citation references may be unresolved if the target paper is outside the collected dataset.
        - Historical source coverage may produce sparse incoming-citation relationships.
        - Domain labels and author IDs come from the cleaned dataset and may contain no controlled vocabulary.
        - Cosine similarity measures structural similarity, not factual paper quality or final relevance.
        """
    )
